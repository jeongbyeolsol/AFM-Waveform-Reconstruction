"""Map WaveMode waveform features onto candidate co-indexed spatial channels.

Place beside 07_waveform_decomposition.py in datasets/scripts/. Reuses its
reference fitting and calibration. Scalar channels are read in full; fast
waveforms are read one block at a time. Coordinates share the scalar block
index provisionally: matching lengths and scan geometry are not proof of
fast/slow acquisition correspondence. No material labels or force inversion.
"""
from pathlib import Path
import argparse
import csv
import importlib.util
import json
import math

import h5py
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

DATASETS = Path(__file__).resolve().parents[1]
CHANNELS = {
    'x_um': ('in_position_x', 'meter (m)', 1e6),
    'y_um': ('in_position_y', 'meter (m)', 1e6),
    'z_nm': ('in_position_z', 'meter (m)', 1e9),
    'topography_nm': ('Topography', 'meter (m)', 1e9),
    'slow_deflection_V': ('in_deflection', 'volt (V)', 1),
    'wavemode_baseline_V': ('wavemode_baseline', 'volt (V)', 1),
    'nma_baseline_V': ('nma_deflection_baseline', 'volt (V)', 1),
    'z_pid_nm': ('ctrl_z_pid_command', 'meter (m)', 1e9),
}
FEATURES = ['mean_voltage_V', 'pp_voltage_V', 'amplitude_scale', 'shift_samples',
            'intercept_equivalent_nm', 'rmse_shifted_nm', 'r2_shifted']


def load07():
    path = Path(__file__).with_name('07_waveform_decomposition.py')
    if not path.is_file():
        raise FileNotFoundError(f'Place 07_waveform_decomposition.py beside this script: {path}')
    spec = importlib.util.spec_from_file_location('decomposition07', path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def clean(v):
    if isinstance(v, dict): return {k: clean(x) for k,x in v.items()}
    if isinstance(v, (list, tuple)): return [clean(x) for x in v]
    if isinstance(v, np.ndarray): return clean(v.tolist())
    if isinstance(v, np.generic): return clean(v.item())
    if isinstance(v, float) and not math.isfinite(v): return None
    return v


def stats(x):
    x = np.asarray(x, dtype=float); x = x[np.isfinite(x)]
    if not len(x): return {'n': 0}
    return dict(n=len(x), min=x.min(), median=np.median(x), max=x.max(),
                mean=x.mean(), std=x.std(), p05=np.quantile(x,.05), p95=np.quantile(x,.95))


def scalar(group, count, key, cfg, mod):
    sid, unit, factor = cfg
    ds = mod.find_signal(group, 'signal_id', sid)
    if ds.shape != (count,): raise ValueError(f'{ds.name}: scalar shape {ds.shape}, expected {(count,)}')
    raw = ds[:]
    if np.issubdtype(ds.dtype, np.integer):
        lo, hi, slope, offset = mod.mapping(ds, unit)
        valid = (raw >= lo) & (raw <= hi)
        a = raw.astype(float)*slope+offset
        a[~valid] = np.nan
        print(f'  {key}: {ds.name}, slope={slope:.10g}, invalid={np.count_nonzero(~valid)}')
    elif np.issubdtype(ds.dtype, np.floating):
        # Float topography is already in the declared physical unit.
        if mod.text(ds.attrs.get('signal_unit','')) != unit:
            raise ValueError(f'{ds.name}: floating signal unit is not {unit}')
        a = raw.astype(float)
        print(f'  {key}: {ds.name}, physical float (no rescaling except unit prefix)')
    else: raise ValueError(f'{ds.name}: unsupported dtype {ds.dtype}')
    a *= factor
    a[~np.isfinite(a)] = np.nan
    return a


def ranks(x):
    _, inv, counts = np.unique(x, return_inverse=True, return_counts=True)
    return (np.cumsum(counts)-.5*(counts-1))[inv]


def correlation(x,y):
    mask = np.isfinite(x) & np.isfinite(y)
    x,y = np.asarray(x)[mask],np.asarray(y)[mask]
    def pear(a,b):
        if len(a)<3 or np.ptp(a)==0 or np.ptp(b)==0: return None
        return float(np.corrcoef(a,b)[0,1])
    return dict(n=len(x), pearson=pear(x,y), spearman=pear(ranks(x),ranks(y)))


def geometry(c, shape):
    x,y = c['x_um'].reshape(shape),c['y_um'].reshape(shape)
    result = {'candidate_storage_shape_yx': list(shape), 'coordinate_extent_um': {k:stats(c[k]) for k in ('x_um','y_um')}}
    for axis,name in [(1,'adjacent_columns'),(0,'adjacent_rows')]:
        dx,dy = np.diff(x,axis=axis),np.diff(y,axis=axis)
        result[name] = dict(dx_um=stats(dx),dy_um=stats(dy),distance_um=stats(np.hypot(dx,dy)))
    return result


def compare_coordinates(a,b):
    if a['shape'] != b['shape']: return {'warning':'Different grid shapes; no candidate index comparison'}
    shape = a['shape']; ax,ay = [a['channels'][k].reshape(shape) for k in ('x_um','y_um')]
    bx,by = [b['channels'][k].reshape(shape) for k in ('x_um','y_um')]
    pitch = []
    for axis in (0,1):
        d=np.hypot(np.diff(ax,axis=axis),np.diff(ay,axis=axis)); d=d[np.isfinite(d)&(d>0)]
        if len(d): pitch.append(float(np.median(d)))
    p=min(pitch) if pitch else None
    out={'reference_neighbor_pitch_um':p,'candidates':{},'note':'Scalar coordinate correspondence only; no registration applied and no waveform pair claimed.'}
    for name,axes in [('same_index',()),('reverse_columns',(1,)),('reverse_rows',(0,)),('reverse_both',(0,1))]:
        xx,yy=(np.flip(bx,axes),np.flip(by,axes)) if axes else (bx,by)
        d=np.hypot(ax-xx,ay-yy); valid=d[np.isfinite(d)]
        v=stats(valid); v['fraction_within_one_pitch']=float(np.mean(valid<=p)) if p and len(valid) else None
        out['candidates'][name]=v
    return out


def plot_maps(out,prefix,xy,values,keys,title):
    n=len(keys); fig,axs=plt.subplots(math.ceil(n/3),3,squeeze=False,figsize=(13,4*math.ceil(n/3)),layout='constrained')
    for ax,key in zip(axs.flat,keys):
        v=values[key]; mask=np.isfinite(v)&np.isfinite(xy[0])&np.isfinite(xy[1])
        if np.any(mask):
            im=ax.scatter(xy[0][mask],xy[1][mask],c=v[mask],s=8,marker='s',linewidths=0,cmap='viridis',rasterized=True)
            fig.colorbar(im,ax=ax,shrink=.8)
        else: ax.text(.5,.5,'No valid values',ha='center',transform=ax.transAxes)
        ax.set(title=key,xlabel='Position X (µm)',ylabel='Position Y (µm)',aspect='equal')
    for ax in list(axs.flat)[n:]: ax.set_visible(False)
    fig.suptitle(title+' — provisional co-indexing; measured X/Y, no interpolation')
    fig.savefig(out/f'{prefix}.png',dpi=150); plt.close(fig)


def plot_groups(out,prefix,xy,v):
    shift=v['shift_samples']; cls=np.where(shift<=4,0,np.where(shift<=7,1,2)); valid=np.isfinite(shift)
    fig,ax=plt.subplots(1,3,figsize=(14,4.3),layout='constrained')
    for j,label in enumerate(['≤4 (low)','5–7 (middle)','≥8 (high)']):
        mask=valid&(cls==j); ax[0].scatter(xy[0][mask],xy[1][mask],s=9,label=label,alpha=.8)
        ax[1].scatter(shift[mask],v['amplitude_scale'][mask],s=8,label=label,alpha=.4)
        if 'topography_nm' in v: ax[2].scatter(v['topography_nm'][mask],shift[mask],s=8,label=label,alpha=.4)
    ax[0].set(xlabel='Position X (µm)',ylabel='Position Y (µm)',aspect='equal',title='Exploratory shift groups'); ax[0].legend(fontsize=8)
    ax[1].set(xlabel='Shift (samples)',ylabel='Amplitude scale',title='Amplitude vs shift')
    ax[2].set(xlabel='Topography (nm)',ylabel='Shift (samples)',title='Topography vs shift (if available)')
    fig.suptitle('Thresholds inherited from step 07; not material labels')
    fig.savefig(out/f'{prefix}_shift_groups.png',dpi=150); plt.close(fig)
    result={}
    for j,label in enumerate(['low_le4','middle_5to7','high_ge8']):
        mask=valid&(cls==j)
        result[label]={'count':int(mask.sum()),'fraction':float(mask.sum()/valid.sum()) if valid.sum() else None,
                       'features':{k:stats(a[mask]) for k,a in v.items() if k not in ('x_um','y_um')}}
    return result


def analyze_segment(g,fit,sensitivity,args,out,mod):
    dims=np.asarray(g.attrs['rect_axis_size'],dtype=np.int64).ravel()
    if dims.size!=2 or np.any(dims<=0): raise ValueError(f'{g.name}: invalid rect_axis_size')
    nx,ny=map(int,dims); shape=(ny,nx); count=nx*ny; n=fit.n
    name=mod.text(g.attrs['segment_name']); prefix=g.name.rsplit('/',1)[-1]+'_'+name.lower()
    print(f'\n{name}: {count:,} scalar records; candidate grid {shape}')
    channels={}; warnings=[]
    for key,cfg in CHANNELS.items():
        try: channels[key]=scalar(g,count,key,cfg,mod)
        except (KeyError,ValueError) as e:
            if key in ('x_um','y_um'): raise
            warnings.append(f'{key}: {e}'); print('  WARNING:',warnings[-1])
    if not np.any(np.isfinite(channels['x_um'])&np.isfinite(channels['y_um'])): raise ValueError('No valid coordinate pairs')
    ds=mod.find_signal(g,'signal_id',mod.SIGNAL_ID); m=mod.mapping(ds,'volt (V)')
    if ds.shape!=(count*n,): raise ValueError(f'{ds.name}: waveform length mismatch')
    if ds.chunks!=(n,): warnings.append('Fast waveform chunks do not match inferred block length')
    # Uniform coverage in candidate storage grid plus original step-07 sample.
    rows=np.arange(0,ny,args.stride); cols=np.arange(0,nx,args.stride)
    grid=(rows[:,None]*nx+cols[None,:]).ravel()
    random=np.sort(np.random.default_rng(args.seed).choice(count,min(count,args.n_random),replace=False))
    idx=np.union1d(grid,random); isgrid=np.isin(idx,grid); israndom=np.isin(idx,random)
    print(f'  grid={len(grid):,}; random={len(random):,}; union={len(idx):,}; fitting block-wise')
    records=[]; skipped=0
    for j,i in enumerate(idx):
        raw=ds[int(i)*n:(int(i)+1)*n]
        record={'block':int(i),'candidate_row':int(i)//nx,'candidate_col':int(i)%nx,
                'grid_sample':bool(isgrid[j]),'random_sample':bool(israndom[j])}
        record.update({k:float(a[i]) for k,a in channels.items()})
        try:
            v=mod.calibrate(raw,m); info,*_=fit.fit(v*sensitivity*1e9)
            record.update(mean_voltage_V=float(v.mean()),pp_voltage_V=float(np.ptp(v)),
                          endpoint_samples=int(np.count_nonzero((raw==m[0])|(raw==m[1]))),**info)
        except ValueError as e:
            skipped+=1; record['fit_error']=str(e)
        records.append(record)
        if (j+1)%1024==0: print(f'  fitted {j+1:,}/{len(idx):,}',flush=True)
    keys=list(dict.fromkeys(k for r in records for k in r))
    with (out/f'{prefix}_spatial_features.csv').open('w',newline='',encoding='utf-8') as fp:
        writer=csv.DictWriter(fp,fieldnames=keys); writer.writeheader(); writer.writerows(clean(records))
    def column(k): return np.array([r.get(k) if r.get(k) is not None else np.nan for r in records],dtype=float)
    values={k:column(k) for k in list(channels)+FEATURES}; xy=(values['x_um'],values['y_um'])
    # Systematic grid only for maps and descriptive correlations: avoid overweighting random overlap.
    gv={k:v[isgrid] for k,v in values.items()}; gxy=(gv['x_um'],gv['y_um'])
    plot_maps(out,prefix+'_feature_maps',gxy,gv,FEATURES[:6],name+' waveform features')
    plot_maps(out,prefix+'_scalar_maps',gxy,gv,[k for k in channels if k not in ('x_um','y_um')],name+' scalar channels')
    groups=plot_groups(out,prefix,gxy,gv)
    comparisons={f'{k}__{z}':correlation(gv[k],gv[z]) for k in FEATURES for z in channels}
    comparisons['amplitude_scale__shift_samples']=correlation(gv['amplitude_scale'],gv['shift_samples'])
    # Step 07 repeatability: compare recomputed features against previous CSV if present.
    previous=args.previous_dir/args.current_stem/f'{prefix}_features.csv'
    check={'previous_csv':str(previous),'available':previous.is_file()}
    if previous.is_file():
        byindex={r['block']:r for r in records}; errors={k:[] for k in FEATURES}; matched=0
        with previous.open(newline='',encoding='utf-8') as fp:
            for old in csv.DictReader(fp):
                new=byindex.get(int(old['block']))
                if not new or 'fit_error' in new: continue
                matched+=1
                for k in FEATURES:
                    if old.get(k) not in (None,'') and new.get(k) is not None: errors[k].append(abs(float(old[k])-float(new[k])))
        check.update(matched=matched,max_absolute_difference={k:max(v) if v else None for k,v in errors.items()})
    inventory=[{'path':d.name,'signal_id':mod.text(d.attrs.get('signal_id','')),'signal_name':mod.text(d.attrs.get('signal_name','')),'shape':list(d.shape),'dtype':str(d.dtype)} for d in g.values() if isinstance(d,h5py.Dataset)]
    summary=dict(segment=name,grid_sample_count=len(grid),random_sample_count=len(random),union_count=len(idx),failed_fits=skipped,
                 geometry=geometry(channels,shape),scalar_channels=list(channels),warnings=warnings,
                 feature_statistics_grid={k:stats(gv[k]) for k in FEATURES},shift_groups_grid=groups,
                 correlations_grid=comparisons,step07_comparison=check,channel_inventory=inventory)
    print('  grid group fractions:',{k:v['fraction'] for k,v in groups.items()})
    print('  step 07 comparison:',check)
    for k in ('shift_samples__topography_nm','mean_voltage_V__nma_baseline_V','amplitude_scale__shift_samples'):
        if k in comparisons: print(' ',k,comparisons[k])
    return {'summary':summary,'channels':channels,'shape':shape,'id':mod.text(g.attrs['segment_id'])}


def inspect(path,args,mod):
    out=args.output_dir/path.stem; out.mkdir(parents=True,exist_ok=True); args.current_stem=path.stem
    print(f'\nFile: {path.resolve()}\nOutput: {out}\nNo force reconstruction or material assignment; coordinate association provisional.')
    with h5py.File(path,'r') as f:
        g=f['group_0000']; ref=mod.find_signal(g,'signal_name','WaveMode Free Wave')
        if ref.ndim!=1 or not 8<=ref.size<=10000 or 2*args.max_shift+8>ref.size: raise ValueError('Invalid reference/window')
        sensitivity=float(g.attrs['spm_probe_calibration_deflection_sensitivity'])
        if not np.isfinite(sensitivity) or sensitivity<=0: raise ValueError('Invalid sensitivity')
        fit=mod.ReferenceFit(mod.calibrate(ref[()],mod.mapping(ref,'meter (m)'))*1e9,args.max_shift)
        seg=[o for o in g.values() if isinstance(o,h5py.Group) and mod.text(o.attrs.get('segment_id','')) in ('scan_forward','scan_backward')]
        if not seg: raise ValueError('No scan segments')
        results=[analyze_segment(s,fit,sensitivity,args,out,mod) for s in seg]
    forward=[r for r in results if r['id']=='scan_forward']; backward=[r for r in results if r['id']=='scan_backward']
    pair=compare_coordinates(forward[0],backward[0]) if len(forward)==len(backward)==1 else {'warning':'Expected one forward and one backward segment'}
    print('\nForward/backward scalar coordinate candidate comparison:',clean(pair))
    summary=dict(file=str(path.resolve()),stride=args.stride,seed=args.seed,max_shift=args.max_shift,reference_samples=fit.n,
                 fit_core=[int(fit.core[0]),int(fit.core[-1])],sensitivity_m_per_V=sensitivity,
                 segments=[r['summary'] for r in results],coordinate_comparison=pair,
                 limitations=['Fast/scalar co-indexing is a hypothesis, not independently verified','Candidate row/column shape assumes rect_axis_size is X,Y; inspect actual coordinate increments','No phase/material labels, modulus or force inferred','Spatial autocorrelation makes naive significance tests inappropriate; correlations descriptive','Maps and correlations use systematic grid only; CSV includes additional random blocks','Shift group thresholds chosen from step 07 exploratory data; not a classifier','No registration applied; same block does not imply same location'])
    with (out/'spatial_summary.json').open('w',encoding='utf-8') as fp: json.dump(clean(summary),fp,indent=2,allow_nan=False)
    print('Completed:',path.name)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--data-dir',type=Path,default=DATASETS/'Polzmer_WMNMA'); p.add_argument('--output-dir',type=Path,default=DATASETS/'figures'/'08_spatial_feature_mapping')
    p.add_argument('--previous-dir',type=Path,default=DATASETS/'figures'/'07_waveform_decomposition')
    s=p.add_mutually_exclusive_group(); s.add_argument('--file',type=Path); s.add_argument('--all',action='store_true')
    p.add_argument('--stride',type=int,default=8,help='Candidate grid stride in each axis (8 => 64x64 at 512x512)')
    p.add_argument('--n-random',type=int,default=512); p.add_argument('--seed',type=int,default=42); p.add_argument('--max-shift',type=int,default=40)
    args=p.parse_args()
    if args.stride<1 or not 1<=args.n_random<=10000 or args.seed<0 or not 0<=args.max_shift<=200: p.error('Invalid stride/random count/seed/max shift')
    paths=[args.file] if args.file else sorted(args.data_dir.glob('*.nhf'))
    if not paths: p.error(f'No NHF files in {args.data_dir}')
    mod=load07()
    for path in paths if args.all else paths[:1]: inspect(path,args,mod)

if __name__=='__main__': main()
