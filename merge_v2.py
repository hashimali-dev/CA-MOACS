"""Merges results/v2_jobs.pkl (final, shared-pheromone CA-MOACS) into the usual result files.
The first-version CA-MOACS runs are kept as the ablation 'CA-MOACS-MP' (multi-pheromone) in E1 and E12X.
Originals are in results/v1_multipheromone/."""
import pickle, copy
V1 = 'results/v1_multipheromone'; R = 'results'
v2 = pickle.load(open(f'{R}/v2_jobs.pkl', 'rb'))
L = lambda f: pickle.load(open(f'{V1}/{f}', 'rb'))
def ex(r): return r.get('exp') or r.get('kw', {}).get('exp')
new = lambda mod, exps, algs=None: [r for r in v2 if r['_mod'] == mod and ex(r) in exps and (algs is None or r['alg'] in algs)]
CAF = {'CA-MOACS', 'CA-MOACS-noLS', 'CA-MOACS-S', 'WS-ACS'}

# raw.pkl (E1, E2, E3)
old = L('raw.pkl'); out = []
for r in old:
    if ex(r) == 'E1' and r['alg'] == 'CA-MOACS':
        r = copy.deepcopy(r); r['alg'] = 'CA-MOACS-MP'; out.append(r)
    elif r.get('kind') == 'mo' and r['alg'] in CAF:
        continue
    else:
        out.append(r)
out += new('RE', {'E1', 'E2', 'E3'}); pickle.dump(out, open(f'{R}/raw.pkl', 'wb')); print('raw', len(out))
pickle.dump(new('RE', {'E4'}), open(f'{R}/raw_E4.pkl', 'wb'))
e6 = [r for r in L('raw_E6.pkl') if r['alg'] != 'CA-MOACS'] + new('RE', {'E6'}); pickle.dump(e6, open(f'{R}/raw_E6.pkl', 'wb'))
e7 = [r for r in L('raw_E7.pkl') if r['alg'] != 'CA-MOACS'] + new('RX', {'E7'}); pickle.dump(e7, open(f'{R}/raw_E7.pkl', 'wb'))
o8 = L('raw_E8_E9_E10.pkl')
e8 = [r for r in o8 if 'greedy' in r or (r['exp'] == 'E8' and r['alg'] != 'CA-MOACS')] + new('RX', {'E8', 'E9', 'E10'}, {'CA-MOACS', 'NSGA-II', 'MOEA/D', 'NSGA-II+CALS'})
e8 = [r for r in e8 if not ('greedy' not in r and r['exp'] == 'E8' and r['alg'] == 'CA-MOACS-noPher')]
pickle.dump(e8, open(f'{R}/raw_E8_E9_E10.pkl', 'wb')); print('E8-10', len(e8))
pickle.dump(new('RX', {'E8', 'E11'}, {'CA-MOACS-noPher'}), open(f'{R}/raw_E11.pkl', 'wb'))
o12 = pickle.load(open(f'{V1}/raw_E12_E13.pkl', 'rb')) if False else pickle.load(open(f'{R}/raw_E12_E13_pre_v2.pkl', 'rb'))
k12 = [r for r in o12 if 'greedy' in r or (r['alg'] in ('P-ACO', 'P-ACO+CALS')) or (r['exp'] == 'E13' and r['alg'] in ('NSGA-II', 'MOEA/D'))]
mp = []
for r in o8:
    if 'greedy' not in r and r['exp'] == 'E8' and r['alg'] == 'CA-MOACS':
        r = copy.deepcopy(r); r['alg'] = 'CA-MOACS-MP'; r['exp'] = 'E12X'; mp.append(r)
k12 += mp + new('R2', {'E12X', 'E13', 'E13C'})
pickle.dump(k12, open(f'{R}/raw_E12_E13.pkl', 'wb')); print('E12-13', len(k12))
