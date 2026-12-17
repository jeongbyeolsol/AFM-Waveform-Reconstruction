#!/usr/bin/env bash
# Research Log 06-1: matched 100-epoch rerun and 25/50/100 validation-best evaluation.
# Save as scripts/run_progressive_airp_budget_sweep.sh, run from the repository.
# Usage: bash scripts/run_progressive_airp_budget_sweep.sh [--epochs 100]
set -Eeuo pipefail
ROOT=$(git -C "$(dirname "$(realpath "${BASH_SOURCE[0]}")")" rev-parse --show-toplevel)
cd "$ROOT"
EPOCHS=100
if (( $# )); then
    [[ $# == 2 && $1 == --epochs && $2 =~ ^[1-9][0-9]*$ ]] || { echo 'usage: --epochs POSITIVE_INTEGER' >&2; exit 2; }
    EPOCHS=$2
fi
(( EPOCHS >= 50 )) || { echo 'epochs must be >=50 for 25/50 milestone evaluation' >&2; exit 2; }
PY=(conda run --no-capture-output -n "${MICROSCOPY_ENV:-microscopy}" python)
RUNNER=experiments/01_progressive_benchmark.py
BASE=results/progressive
SUITE_ID="$(date -u +%Y%m%dT%H%M%SZ)_airp_sweep_e${EPOCHS}_$$"
SUITE="results/progressive_airp_extended/$SUITE_ID"
[[ ! -e "$SUITE" ]] || { echo "Suite already exists: $SUITE" >&2; exit 1; }
mkdir -p "$SUITE/configs"
HEAD_SHA=$(git rev-parse HEAD)
SOURCE_PATHS=(src/progressive "$RUNNER" configs/progressive.yaml tests/test_progressive.py tests/test_progressive_v02.py tests/test_progressive_v03.py tests/test_progressive_v04.py tests/test_progressive_v041.py)
source_hash() { find "${SOURCE_PATHS[@]}" -type f \( -name '*.py' -o -name '*.yaml' \) -not -path '*/__pycache__/*' -print0 | sort -z | xargs -0 sha256sum | sha256sum | cut -d' ' -f1; }
SOURCE_HASH=$(source_hash)
cp "$(realpath "${BASH_SOURCE[0]}")" "$SUITE/launcher.sh"
git status --porcelain > "$SUITE/git_status_before.txt"
# Require tracked historical configs/history and unchanged source throughout.
printf 'suite_id=%s\nstarted_utc=%s\ngit_commit=%s\nsource_content_sha256=%s\nepochs=%s\nmode=legacy_AIRP_milestone_sweep\n' "$SUITE_ID" "$(date -u +%FT%TZ)" "$HEAD_SHA" "$SOURCE_HASH" "$EPOCHS" > "$SUITE/suite_info.txt"
CURRENT=setup
finish(){ local rc=$?; printf 'finished_utc=%s\nexit_code=%s\nlast_stage=%s\n' "$(date -u +%FT%TZ)" "$rc" "$CURRENT" >> "$SUITE/suite_info.txt"; git status --porcelain > "$SUITE/git_status_after.txt" || true; echo "Suite: $SUITE (exit $rc, stage $CURRENT)"; }
trap finish EXIT
check_source(){ [[ $(git rev-parse HEAD) == "$HEAD_SHA" && $(source_hash) == "$SOURCE_HASH" ]] || { echo 'Source or HEAD changed: aborting.' >&2; return 1; }; }
printf '#!/usr/bin/env bash\nset -Eeuo pipefail\n' > "$SUITE/commands.sh"
printf 'stage\tcompleted_utc\n' > "$SUITE/completed.tsv"
run(){ CURRENT=$1; shift; check_source; { printf '%q ' "$@"; printf '\n'; } >> "$SUITE/commands.sh"; echo "=== $CURRENT ==="; "$@" </dev/null; check_source; printf '%s\t%s\n' "$CURRENT" "$(date -u +%FT%TZ)" >> "$SUITE/completed.tsv"; }
# Small standalone audit helper; tracked alongside suite summaries for reproducibility.
cat > "$SUITE/audit.py" <<'PY'
import csv, hashlib, json, math, sys
from pathlib import Path
import yaml

suite, sid, epochs, stage = Path(sys.argv[1]), sys.argv[2], int(sys.argv[3]), sys.argv[4]
base = Path('results/progressive')
old = {a: base / f'20261216-{clock}_pilot_{a}_20261216T123715Z_59788_nhf' for a,clock in [('A','213737'),('I','213815'),('R','213850'),('P','213940')]}
p0 = base / '20261217T105830Z_spdx_core_e50_65076_train_P0'

def load(p): return json.loads(p.read_text())
def dump(p, x): p.write_text(json.dumps(x, indent=2, allow_nan=False)+'\n')
def sha(p): return hashlib.sha256(p.read_bytes()).hexdigest()
def rows(p):
    with p.open(newline='') as f: return list(csv.DictReader(f))
def write(p, rr):
    with p.open('w', newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(dict.fromkeys(k for r in rr for k in r))); w.writeheader(); w.writerows(rr)
def train(a): return base / f'{sid}_train_{a}'
caps = sorted({25, 50, epochs})
def ev(a, cap): return base / f'{sid}_eval_e{cap}_{a}'
def cfg(a): return suite / 'configs' / f'{a}.yaml'
def require(ok, msg):
    if not ok: raise RuntimeError(msg)

if stage == 'prepare':
    for a,p in old.items():
        c=yaml.safe_load((p/'resolved_config.yaml').read_text())['config']
        require(c['train']['epochs']==5, f'{a}: unexpected historical epoch cap')
        require((c['model']['name'],c['train']['loss'],c['train']['state_mode']) == {'A':('mlp','full_mse','teacher_forced'),'I':('mlp','incremental','teacher_forced'),'R':('mlp','full_mse','rollout'),'P':('interpolation_residual','full_mse','teacher_forced')}[a], f'{a}: unexpected historical arm')
        c['train'].update(epochs=epochs, smoke=False, save_epochs=sorted({e for e in (5,10,20,25,30,50,75,100,epochs) if e<=epochs}), extra_val_criteria=[], schedule_lr=None)
        c['model']['input_encoding']={'mode':'legacy'}
        c['run'].update(tag=f'airp_{a}',progress='log',progress_interval=30)
        c['eval'].update(nearest_path_nfe=[],trajectory_metrics=False)
        cfg(a).write_text(yaml.safe_dump(c,sort_keys=False))
    dump(suite/'historical_sources.json',{a:{'path':str(p),'config_sha256':sha(p/'resolved_config.yaml')} for a,p in old.items()})
elif stage == 'lock':
    ranking=[]; hist=[]; prefix={}; lock={}; summaries={a:load(train(a)/'run_summary.json') for a in old}
    expected=load(old['A']/'run_summary.json')
    refnorm=load(old['A']/'data/normalization.json')
    hk=['train_loss','rollout_loss','rollout_active','val_missing_rmse_norm','val_per_budget','batches']
    hashes=[]; orders=[]
    for a,p in old.items():
        r=summaries[a]; h=load(train(a)/'train_history.json'); orig=load(p/'train_history.json')
        require(r['evaluation_performed'] is False,f'{a}: unexpected evaluation')
        require(r['split_hash']==expected['split_hash'] and r['subset_hashes']==expected['subset_hashes'] and r['counts']==expected['counts'],f'{a}: historical split/subset mismatch')
        require(load(train(a)/'data/normalization.json')==refnorm,f'{a}: historical normalization mismatch')
        require(r['train_budgets']==expected['train_budgets'],f'{a}: train budgets mismatch')
        for pattern in ('nested_uniform','independent_uniform'):
            require(rows(train(a)/'forward'/f'mask_indices_{pattern}.csv')==rows(p/'forward'/f'mask_indices_{pattern}.csv'), f'{a}: {pattern} mask mismatch')
        require(len(h['history'])==epochs and h['cost']['optimizer_updates']==89*epochs and all(x['batches']==89 for x in h['history']),f'{a}: wrong update count')
        require(h['n_params']==orig['n_params'] and h['loss']==orig['loss'] and h['state_mode']==orig['state_mode'],f'{a}: model/training mismatch')
        require(r.get('encoding',{}).get('mode')=='legacy',f'{a}: not legacy encoding')
        require(all(math.isfinite(x['val_missing_rmse_norm']) and math.isfinite(x['train_loss']) for x in h['history']),f'{a}: nonfinite training')
        best=min(h['history'],key=lambda x:x['val_missing_rmse_norm'])
        require(best['epoch']==h['best_epoch'] and best['val_missing_rmse_norm']==h['best_val_score'],f'{a}: incorrect best checkpoint')
        prefix[a]={'exact_first5':all(x.get(k)==y.get(k) for x,y in zip(h['history'][:5],orig['history']) for k in hk),'max_abs_val_diff':max(abs(x['val_missing_rmse_norm']-y['val_missing_rmse_norm']) for x,y in zip(h['history'][:5],orig['history']))}
        hashes.append(h['init_param_sha256']); orders.append([x['batch_order_sha256'] for x in h['history']])
        for x in h['history']:
            hist.append({'arm':a,'epoch':x['epoch'],'train_loss':x['train_loss'],'val_missing_rmse_norm':x['val_missing_rmse_norm'],'rollout_loss':x.get('rollout_loss'),'batch_order_sha256':x['batch_order_sha256']})
        for cap in sorted({5,epochs,*[e for e in (10,20,25,30,50,75,100) if e<=epochs]}):
            b=min(h['history'][:cap],key=lambda x:x['val_missing_rmse_norm'])
            ranking.append({'arm':a,'epoch_cap':cap,'best_epoch':b['epoch'],'best_val':b['val_missing_rmse_norm'],'last_val':h['history'][cap-1]['val_missing_rmse_norm'],'n_params':h['n_params'],'full_run_train_seconds':h['train_seconds'],'full_run_updates':h['cost']['optimizer_updates'],'full_run_grad_forward_rows':h['cost']['grad_forward_rows'],'full_run_nograd_rollout_rows':h['cost']['nograd_rollout_rows']})
        lock[a]={}
        milestone={m['epoch']:m for m in h['milestones']}
        for cap in caps:
            b=min(h['history'][:cap],key=lambda x:x['val_missing_rmse_norm'])
            m=milestone[cap]
            checkpoint=train(a)/'checkpoints'/f'best_through_{cap:03d}.pt'
            exact=train(a)/'checkpoints'/f'epoch_{cap:03d}.pt'
            require(checkpoint.is_file() and exact.is_file(),f'{a}/{cap}: milestone checkpoint missing')
            require(sha(checkpoint)==m['best_through_sha256'] and sha(exact)==m['exact_sha256'],f'{a}/{cap}: milestone hash mismatch')
            require(m['best_through_epoch']==b['epoch'] and m['best_through_val_score']==b['val_missing_rmse_norm'],f'{a}/{cap}: incorrect best-through selection')
            require(m['exact_val_score']==h['history'][cap-1]['val_missing_rmse_norm'],f'{a}/{cap}: exact epoch mismatch')
            lock[a][str(cap)]={'checkpoint':str(checkpoint),'sha256':sha(checkpoint),'epoch':b['epoch'],'val_score':b['val_missing_rmse_norm'],'config_sha256':sha(cfg(a))}
        require(sha(train(a)/'checkpoints/best.pt')==lock[a][str(epochs)]['sha256'],f'{a}: final best differs from best-through')
    require(len(set(hashes[:3]))==1,'A/I/R initial parameters differ')
    require(orders[0]==orders[1]==orders[3],'A/I/P batch order differs')
    require(orders[2][0]==orders[0][0],'R warmup batch order differs')
    prefix['batch_rng']={'A_I_P_all_epochs_match':True,'R_epoch1_match':True,'R_all_epochs_match':orders[2]==orders[0],'note':'Original rollout uses the same generator for batch order, budgets, and rollout selection. R may diverge after warmup; preserving historical implementation rather than changing RNG.'}
    p0h=load(p0/'train_history.json'); ph=load(train('P')/'train_history.json')
    prefix['P_vs_Log06_P0']={'epochs_compared':min(epochs,len(p0h['history'])),'exact_shared_history':all(x.get(k)==y.get(k) for x,y in zip(ph['history'],p0h['history']) for k in hk+['batch_order_sha256']),'max_abs_val_diff':max(abs(x['val_missing_rmse_norm']-y['val_missing_rmse_norm']) for x,y in zip(ph['history'],p0h['history']))}
    # A local completed 50-epoch suite may not have been pushed yet. Compare it if present.
    previous=[]
    for candidate in sorted(suite.parent.glob('*_airp_e50_*')):
        info=candidate/'suite_info.txt'
        if not info.is_file() or 'exit_code=0' not in info.read_text().splitlines(): continue
        paths={a:base/f'{candidate.name}_train_{a}' for a in old}
        if not all((p/'train_history.json').is_file() and (p/'run_summary.json').is_file() for p in paths.values()): continue
        records={}
        for a,p in paths.items():
            prior=load(p/'train_history.json'); current=load(train(a)/'train_history.json')
            pr=load(p/'run_summary.json'); cr=summaries[a]
            comparable=(len(prior['history'])==50 and pr['split_hash']==cr['split_hash'] and pr['subset_hashes']==cr['subset_hashes'] and prior.get('init_param_sha256')==current.get('init_param_sha256'))
            keys=hk+['batch_order_sha256','lr_by_group']
            records[a]={'comparable':comparable,'exact_shared_history':comparable and all(x.get(k)==y.get(k) for x,y in zip(current['history'][:50],prior['history']) for k in keys),'max_abs_val_diff':max((abs(x['val_missing_rmse_norm']-y['val_missing_rmse_norm']) for x,y in zip(current['history'][:50],prior['history'])),default=None)}
        previous.append({'suite':str(candidate),'arms':records})
    prefix['local_completed_50epoch_suites']=previous
    dump(suite/'prefix_checks.json',prefix); write(suite/'validation_milestones.csv',ranking); write(suite/'training_history.csv',hist)
    dump(suite/'selection_manifest.json',{'policy':'all four arms and all milestone validation-best checkpoints fixed before any new test evaluation; no test-based checkpoint selection','epoch_caps':caps,'arms':lock})
    print('Prefix diagnostics:',prefix)
    if not previous: print('NOTE: no completed prior local 50-epoch suite found; historical 5-epoch and Log06 P0 comparisons still recorded.')
    if not all(prefix[a]['exact_first5'] for a in old): print('WARNING: some historical training prefixes differ; report as current-code rerun, not an exact continuation.')
    if not prefix['P_vs_Log06_P0']['exact_shared_history']: print('WARNING: P differs from prior P0; investigate provenance before interpreting cross-log differences.')
elif stage == 'check_lock':
    for a,by_cap in load(suite/'selection_manifest.json')['arms'].items():
        for cap,v in by_cap.items():
            require(sha(Path(v['checkpoint']))==v['sha256'] and sha(cfg(a))==v['config_sha256'],f'{a}/{cap}: locked artifact changed')
elif stage == 'summarize':
    lock=load(suite/'selection_manifest.json')['arms']; combined=[]; endpoint=[]; reference=None
    for a,p in old.items():
        t=load(train(a)/'run_summary.json')
        records=[(5,load(p/'train_history.json')['best_epoch'],rows(p/'eval/summary.csv'))]
        for cap in caps:
            r=load(ev(a,cap)/'run_summary.json'); v=lock[a][str(cap)]
            require(r['evaluation_performed'] and r['train']['loaded_checkpoint_sha256']==v['sha256'] and r['train']['epoch']==v['epoch'] and r['train']['val_score']==v['val_score'],f'{a}/{cap}: wrong evaluated checkpoint')
            require(r['split_hash']==t['split_hash'] and r['subset_hashes']==t['subset_hashes'],f'{a}/{cap}: evaluation subset mismatch')
            rr=rows(ev(a,cap)/'eval/summary.csv'); require(rr and all(float(x['obs_max_abs'])==0 for x in rr),f'{a}/{cap}: DC failure')
            require(all(math.isfinite(float(x['rmse_missing'])) for x in rr),f'{a}/{cap}: nonfinite RMSE')
            baselines=[(x['pattern'],x['method'],x['K'],x['rmse_missing']) for x in rr if x['method'] in ('linear','pchip')]
            if reference is None: reference=baselines
            else: require(baselines==reference,f'{a}/{cap}: interpolation results differ')
            records.append((cap,v['epoch'],rr))
        for cap, selected_epoch, record in records:
            combined.extend({'arm':a,'epoch_cap':cap,'selected_epoch':selected_epoch,**x} for x in record)
            for pat in ('nested_uniform','independent_uniform'):
                x=[z for z in record if z['pattern']==pat and z['method']=='direct']; require(sorted(int(z['K']) for z in x)==[16,24,32,48,64,96,128],f'{a}/{cap}: missing direct budgets')
                d={int(z['K']):float(z['rmse_missing']) for z in x}
                endpoint.append({'arm':a,'epoch_cap':cap,'selected_epoch':selected_epoch,'pattern':pat,'mean_7K_missing_rmse_V':sum(d.values())/7,'mean_K16_K32_missing_rmse_V':(d[16]+d[32])/2,**{f'K{k}_V':d[k] for k in sorted(d)}})
    write(suite/'test_summary.csv',combined); write(suite/'direct_endpoints.csv',endpoint)
    dump(suite/'checks.json',{'historical_split_norm_mask_match':True,'matched_AIR_initialization':True,'matched_AIP_batch_order':True,'R_warmup_batch_order_match':True,'matched_updates':True,'validation_checkpoint_lock_match':True,'all_observed_errors_zero':True,'interpolation_baselines_match':True,'finite_missing_rmse':True,'all_invariants_pass':True,'epoch_caps':caps,'evaluation_runs':len(caps)*4,'scope':'single seed, exploratory in-file; same test file previously examined; train-only runner loads test values for metadata/plots but computes no test metrics before lock','cost_note':'R has additional gradient/no-grad forward work and shares batch RNG with rollout selection; matched optimizer updates, not compute or post-warmup R batch order; P has more parameters'})
    print('Completed direct endpoints:',suite/'direct_endpoints.csv')
else: raise ValueError(stage)
PY
run prepare "${PY[@]}" "$SUITE/audit.py" "$SUITE" "$SUITE_ID" "$EPOCHS" prepare
for t in tests/test_progressive.py tests/test_progressive_v02.py tests/test_progressive_v03.py tests/test_progressive_v04.py tests/test_progressive_v041.py; do
    run "$(basename "$t" .py)" "${PY[@]}" "$t"
done
for arm in A I R P; do
    run "train_$arm" "${PY[@]}" "$RUNNER" --config "$SUITE/configs/$arm.yaml" --no-smoke --train-only --run-id "${SUITE_ID}_train_$arm"
done
run freeze_checkpoints "${PY[@]}" "$SUITE/audit.py" "$SUITE" "$SUITE_ID" "$EPOCHS" lock
CAPS=(25 50)
if (( EPOCHS > 50 )); then CAPS+=("$EPOCHS"); fi
for cap in "${CAPS[@]}"; do
    printf -v padded '%03d' "$cap"
    for arm in A I R P; do
        run "lock_before_e${cap}_${arm}" "${PY[@]}" "$SUITE/audit.py" "$SUITE" "$SUITE_ID" "$EPOCHS" check_lock
        run "eval_e${cap}_${arm}" "${PY[@]}" "$RUNNER" --config "$SUITE/configs/$arm.yaml" --no-smoke --checkpoint "$BASE/${SUITE_ID}_train_$arm/checkpoints/best_through_${padded}.pt" --run-id "${SUITE_ID}_eval_e${cap}_${arm}"
    done
done
run final_lock "${PY[@]}" "$SUITE/audit.py" "$SUITE" "$SUITE_ID" "$EPOCHS" check_lock
run summarize "${PY[@]}" "$SUITE/audit.py" "$SUITE" "$SUITE_ID" "$EPOCHS" summarize
CURRENT=done
