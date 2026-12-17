"""
Pilot implementation of the cost-aware error-mitigation benchmark for
variational-quantum-circuit (VQC) reinforcement learning.

* 4-qubit data-re-uploading VQC, exact statevector simulation in NumPy
* DQN agent; gradients of the circuit by the parameter-shift rule, every
  shifted circuit is itself evaluated under noise (as on hardware)
* "Effective noise model" (see paper, Section IV-B):
    shot noise      binomial sampling with a finite number of shots
    coherent error  constant over-rotation added to every rotation angle
    incoherent      depolarizing factor per 1q gate, 2q gate and idle slot
    readout         symmetric bit-flip probability on measurement
* Mitigation: ZNE (noise scaling 1x,3x,5x + quadratic Richardson),
  DD (idle-error suppression, added pulse error), readout (calibrated inversion)
* Logs reward and circuit-call counts so R(m) can be computed.

Usage: python qrl_pilot.py --env frozenlake --noise shot --mit zne --seed 0
"""
import argparse, json, time, os
import numpy as np
import gymnasium as gym

NQ, L = 4, 2
BS, UPD = 16, 2          # replay batch size, steps between updates
# hyperparameters tuned on noiseless CartPole, seeds 0-4 (final study uses seeds 10-14)
CFG = dict(win0=3.0, sc=(2.4, 3.0, 0.21, 3.0), gamma=0.95, tgt=200, clip=3.0, w0=10.0, b0=10.0, eps_frac=0.6, lr=0.01)
G = 12 * L                      # rotation slots in the circuit
N1Q, N2Q, NIDLE = 12 * L, 3 * L, 6 * L   # 1q gates, CZ gates, idle qubit-slots
ZS = np.array([[1 - 2 * ((i >> (NQ - 1 - q)) & 1) for q in range(NQ)] for i in range(2 ** NQ)], float)
CZ = []
for a in range(NQ - 1):
    m = np.array([1 - 2 * (((i >> (NQ - 1 - a)) & 1) & ((i >> (NQ - 2 - a)) & 1)) for i in range(2 ** NQ)], float)
    CZ.append(m)

# ------------------------------------------------------------------ noise profiles
# severity -> parameters. 'level' follows the paper's 0/1/5/10 % scale.
def noise_profile(kind, level):
    n = dict(shots=0, eps=0.0, mu=0.0, ro=0.0)
    if kind == 'shot':
        n['shots'] = {0: 0, 1: 1000, 5: 100, 10: 10}[level]
    elif kind == 'coherent':
        n['eps'] = level / 100.0                  # over-rotation in radians
    elif kind == 'incoherent':
        n['mu'] = level / 100.0                   # two-qubit gate error probability
    elif kind == 'combined':                      # calibration-style profile
        n.update(shots=100, eps=0.05, mu=0.05, ro=0.05)
    elif kind == 'none':
        pass
    return n

# ------------------------------------------------------------------ simulator
def rot(kind, a):
    c, s = np.cos(a / 2), np.sin(a / 2)
    a = a.astype(np.float32); c, s = np.cos(a / 2), np.sin(a / 2)
    U = np.zeros(a.shape + (2, 2), np.complex64)
    if kind == 'x':
        U[..., 0, 0] = c; U[..., 1, 1] = c; U[..., 0, 1] = -1j * s; U[..., 1, 0] = -1j * s
    elif kind == 'y':
        U[..., 0, 0] = c; U[..., 1, 1] = c; U[..., 0, 1] = -s; U[..., 1, 0] = s
    else:
        U[..., 0, 0] = c - 1j * s; U[..., 1, 1] = c + 1j * s
    return U

def apply1(psi, U, q):
    n = psi.shape[0]
    v = psi.reshape(n, 2 ** q, 2, 2 ** (NQ - 1 - q))
    return np.einsum('nab,nxby->nxay', U, v).reshape(n, -1)

def circuit_Z(ang):
    """ang: (N, G) rotation angles -> exact <Z_q> (N, NQ)."""
    N = ang.shape[0]
    psi = np.zeros((N, 2 ** NQ), np.complex64); psi[:, 0] = 1
    for l in range(L):
        o = 12 * l
        for q in range(NQ): psi = apply1(psi, rot('x', ang[:, o + q]), q)
        for q in range(NQ): psi = apply1(psi, rot('y', ang[:, o + 4 + q]), q)
        for q in range(NQ): psi = apply1(psi, rot('z', ang[:, o + 8 + q]), q)
        for m in CZ: psi = psi * m
    return (np.abs(psi) ** 2) @ ZS

class Backend:
    """Noisy 'device' with optional mitigation; counts circuit executions."""
    ETA_DD, ALPHA = 0.7, 0.25          # DD removes 70% of idle error; idle error = 0.25*mu
    def __init__(self, noise, mit, rng):
        self.n, self.mit, self.rng = noise, set(mit), rng
        self.calls = 0; self.gates = 0
        self.qhat = noise['ro']
        if 'ro' in self.mit and noise['ro'] > 0:      # calibration: 2000 shots on |0> and |1>
            k = rng.binomial(2000, noise['ro'], 2).mean()
            self.qhat = k / 2000

    def _raw(self, ang, lam):
        n = self.n
        e = circuit_Z(ang + n['eps'] * lam)
        mu = n['mu']; p1, p2 = mu / 10, mu
        pid = self.ALPHA * mu
        dd = 'dd' in self.mit
        n1 = N1Q + (2 * NIDLE if dd else 0)
        if dd: pid *= (1 - self.ETA_DD)
        f = (1 - min(lam * p1, .99)) ** n1 * (1 - min(lam * p2, .99)) ** N2Q * (1 - min(lam * pid, .99)) ** NIDLE
        e = e * f * (1 - 2 * n['ro'])                    # readout flips are not noise-scaled
        if n['shots']:
            p = np.clip((1 + e) / 2, 0, 1)
            e = 2 * self.rng.binomial(n['shots'], p) / n['shots'] - 1
        self.calls += ang.shape[0]
        self.gates += ang.shape[0] * (N1Q + N2Q + (2 * NIDLE if dd else 0))
        return e

    def expect(self, ang):
        if 'zne' in self.mit:
            e = 15 / 8 * self._raw(ang, 1) - 5 / 4 * self._raw(ang, 3) + 3 / 8 * self._raw(ang, 5)
        else:
            e = self._raw(ang, 1)
        if 'ro' in self.mit and self.qhat < 0.5:
            e = e / (1 - 2 * self.qhat)
        return np.clip(e, -1, 1) if (self.mit) else e

# ------------------------------------------------------------------ agent
class Agent:
    def __init__(self, env_name, rng, backend, lr=None):
        self.rng, self.be = rng, backend
        self.na = 4 if env_name == 'frozenlake' else 2
        self.win = np.full((L, 4), np.pi if env_name == 'frozenlake' else CFG['win0'])
        self.th = rng.uniform(-np.pi, np.pi, (L, 2, 4)) * 0.5
        if env_name == 'frozenlake': self.w = np.ones(self.na) * 1.0; self.b = np.zeros(self.na)
        else: self.w = np.ones(self.na) * CFG['w0']; self.b = np.ones(self.na) * CFG['b0']
        self.m = {k: 0 for k in 'win th w b'.split()}; self.v = {k: 0 for k in 'win th w b'.split()}
        self.t = 0; self.lr = lr if lr else CFG['lr']
        self.tgt = self.snapshot()

    def snapshot(self): return [x.copy() for x in (self.win, self.th, self.w, self.b)]

    def angles(self, x, params=None):
        win, th = (self.win, self.th) if params is None else params[:2]
        a = np.zeros((x.shape[0], G))
        for l in range(L):
            a[:, 12 * l:12 * l + 4] = win[l] * x
            a[:, 12 * l + 4:12 * l + 8] = th[l, 0]
            a[:, 12 * l + 8:12 * l + 12] = th[l, 1]
        return a

    def q(self, x, params=None):
        w, b = (self.w, self.b) if params is None else params[2:]
        e = self.be.expect(self.angles(x, params))
        return e[:, :self.na] * w + b

    def grad_step(self, S, A, Y):
        """one Adam step on the TD loss using parameter-shift gradients."""
        B = S.shape[0]
        base = self.angles(S)                                   # (B,G)
        shifted = np.repeat(base[:, None, :], 2 * G, 1)         # (B,2G,G)
        for j in range(G):
            shifted[:, 2 * j, j] += np.pi / 2; shifted[:, 2 * j + 1, j] -= np.pi / 2
        E = self.be.expect(shifted.reshape(-1, G)).reshape(B, 2 * G, NQ)
        dE = 0.5 * (E[:, 0::2, :] - E[:, 1::2, :])              # (B,G,NQ) = dE/d angle
        E0 = self.be.expect(base)
        idx = np.arange(B)
        Qa = E0[idx, A] * self.w[A] + self.b[A]
        dQ = 2 * (np.clip(Qa - Y, -CFG['clip'], CFG['clip']) if CFG['clip'] else (Qa - Y)) / B                                    # dLoss/dQ
        gw = np.zeros_like(self.w); gb = np.zeros_like(self.b)
        np.add.at(gw, A, dQ * E0[idx, A]); np.add.at(gb, A, dQ)
        dang = dE[idx, :, A] * (dQ * self.w[A])[:, None]         # (B,G)
        gth = np.zeros_like(self.th); gwin = np.zeros_like(self.win)
        for l in range(L):
            gth[l, 0] = dang[:, 12 * l + 4:12 * l + 8].sum(0)
            gth[l, 1] = dang[:, 12 * l + 8:12 * l + 12].sum(0)
            gwin[l] = (dang[:, 12 * l:12 * l + 4] * S).sum(0)
        grads = dict(win=gwin, th=gth, w=gw, b=gb)
        self.t += 1
        for k, g in grads.items():
            self.m[k] = 0.9 * self.m[k] + 0.1 * g
            self.v[k] = 0.999 * self.v[k] + 0.001 * g * g
            mh = self.m[k] / (1 - 0.9 ** self.t); vh = self.v[k] / (1 - 0.999 ** self.t)
            p = getattr(self, k); p -= (self.lr * (3 if k in ('w', 'b') else 1)) * mh / (np.sqrt(vh) + 1e-8)

# ------------------------------------------------------------------ environments
def make_env(name, seed):
    if name == 'frozenlake':
        env = gym.make('FrozenLake-v1', is_slippery=False, max_episode_steps=30)
        enc = lambda s: np.array([(s >> (3 - i)) & 1 for i in range(4)], float)
    else:
        env = gym.make('CartPole-v1', max_episode_steps=200)
        sc = np.array(CFG['sc'])
        enc = lambda o: np.clip(np.asarray(o, float) / sc, -1, 1)
    return env, enc

def run(env_name, noise_kind, level, mit, seed, episodes, evals, verbose=False):
    rng = np.random.default_rng(seed)
    noise = noise_profile(noise_kind, level)
    be = Backend(noise, mit, rng)
    ag = Agent(env_name, rng, be)
    env, enc = make_env(env_name, seed)
    gamma = 0.95 if env_name == 'frozenlake' else CFG['gamma']
    buf, bs, upd, warm = [], BS, UPD, 50
    phi = (lambda st: -(abs(st // 4 - 3) + abs(st % 4 - 3)) / 6.0) if env_name == 'frozenlake' else None
    steps = 0; rets = []
    for ep in range(episodes):
        eps_greedy = max(0.05, 1 - ep / (CFG['eps_frac'] * episodes))
        s, _ = env.reset(seed=int(rng.integers(1 << 30))); done = False; R = 0
        while not done:
            x = enc(s)
            a = rng.integers(ag.na) if rng.random() < eps_greedy else int(np.argmax(ag.q(x[None])[0]))
            s2, r, term, trunc, _ = env.step(a)
            done = term or trunc; R += r
            rs = r
            if phi is not None: rs = r + gamma * (0.0 if term else phi(s2)) - phi(s)   # potential-based shaping
            buf.append((x, a, rs, enc(s2), float(term)))
            if len(buf) > 5000: buf.pop(0)
            s = s2; steps += 1
            if steps > warm and steps % upd == 0:
                ix = rng.integers(len(buf), size=bs)
                S = np.array([buf[i][0] for i in ix]); A = np.array([buf[i][1] for i in ix])
                Rw = np.array([buf[i][2] for i in ix]); S2 = np.array([buf[i][3] for i in ix])
                T = np.array([buf[i][4] for i in ix])
                Qn = ag.q(S2, params=ag.tgt).max(1)
                ag.grad_step(S, A, Rw + gamma * (1 - T) * Qn)
            if steps % CFG['tgt'] == 0: ag.tgt = ag.snapshot()
        rets.append(R)
    run.agent = ag
    train_calls, train_gates = be.calls, be.gates
    # greedy evaluation under the SAME noise + mitigation
    ev = []
    for _ in range(evals):
        s, _ = env.reset(seed=int(rng.integers(1 << 30))); done = False; R = 0
        while not done:
            a = int(np.argmax(ag.q(enc(s)[None])[0]))
            s, r, term, trunc, _ = env.step(a); done = term or trunc; R += r
        ev.append(R)
    return dict(env=env_name, noise=noise_kind, level=level, mit='+'.join(sorted(mit)) or 'none', seed=seed,
                perf=float(np.mean(ev)), train_return_last20=float(np.mean(rets[-20:])),
                calls=int(train_calls), gates=int(train_gates), episodes=episodes)

if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--env', default='frozenlake'); ap.add_argument('--noise', default='none')
    ap.add_argument('--level', type=int, default=0); ap.add_argument('--mit', default='')
    ap.add_argument('--seed', type=int, default=0); ap.add_argument('--episodes', type=int, default=300)
    ap.add_argument('--evals', type=int, default=20)
    a = ap.parse_args()
    t0 = time.time()
    r = run(a.env, a.noise, a.level, [m for m in a.mit.split(',') if m], a.seed, a.episodes, a.evals)
    r['seconds'] = round(time.time() - t0, 1)
    print(json.dumps(r))
