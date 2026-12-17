"""Frequency analysis of NHF WaveMode waveforms; requires step 07 next to this file.
All frequencies are cycles/sample, not Hz. Spectral energy is descriptive,
not an estimate of material information or actual sparse reconstruction error.
"""
from pathlib import Path
import argparse
import importlib.util
import json
import math
import csv

import h5py
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

DATASETS = Path(__file__).resolve().parents[1]
BANDS = ((0., .01), (.01, .05), (.05, .15), (.15, .5))
GROUPS = ('all', 'low', 'middle', 'high')
COLORS = {'all':'black','low':'tab:blue','middle':'tab:gray','high':'tab:orange'}


def load07():
    path = Path(__file__).with_name('07_waveform_decomposition.py')
    spec = importlib.util.spec_from_file_location('step07', path)
    if spec is None or spec.loader is None or not path.is_file():
        raise FileNotFoundError(f'Required script: {path}')
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def spectrum(x):
    """One-sided power per DFT bin. Hann window; remove weighted DC.
    Sum equals window-weighted mean square after centering (Parseval).
    Not PSD per Hz. Do not compare bin heights across different lengths.
    """
    x = np.asarray(x, dtype=float)
    n = x.shape[-1]
    w = np.hanning(n)
    centered = x - np.sum(x*w, axis=-1, keepdims=True)/w.sum()
    z = np.fft.rfft(centered*w, axis=-1)
    p = np.abs(z)**2/(n*np.sum(w*w))
    p[...,1:-1 if n%2==0 else None] *= 2
    return np.fft.rfftfreq(n), p


def divide(a,b):
    return float(a/b) if b>0 else None


def spectral_stats(f,p):
    total = float(p.sum())
    bands = {}
    for lo,hi in BANDS:
        mask = (f>=lo)&((f<=hi) if hi==.5 else (f<hi))
        bands[f'{lo:g}_to_{hi:g}'] = dict(power_nm2=float(p[mask].sum()), fraction=divide(p[mask].sum(),total))
    return dict(total_windowed_ac_power_nm2=total, spectral_centroid_cycles_per_sample=divide(f@p,total),
                bands=bands, ideal_lowpass_proxy={str(d):dict(nyquist_cycles_per_original_sample=.5/d,
                fraction_above_nyquist=divide(p[f>.5/d].sum(),total)) for d in (2,4,8,16)})


def local_spectrum(r, core, win, hop, cutoff):
    starts = np.arange(0,len(core)-win+1,hop)
    # Add last complete frame so the rightmost core sample is covered.
    starts = np.unique(np.r_[starts,len(core)-win])
    frames = r[:,starts[:,None]+np.arange(win)]
    freq,p = spectrum(frames)
    mask = freq>=cutoff
    if not mask.any(): raise ValueError('STFT cutoff exceeds available frequencies')
    return core[starts]+(win-1)/2, freq, p, p[...,mask].sum(axis=-1)


def write_json(path,d):
    path.write_text(json.dumps(d,indent=2,allow_nan=False),encoding='utf-8')


def save(fig,path):
    fig.savefig(path,dpi=150); plt.close(fig); print('Saved:',path,flush=True)


def plot_power(ax,f,p,label,**kw):
    positive = (f>0)&(p>0)
    ax.semilogy(f[positive],p[positive],label=label,**kw)


def analyze_segment(g,fit,sensitivity,args,out,mod):
    ds=mod.find_signal(g,'signal_id',mod.SIGNAL_ID)
    m=mod.mapping(ds,'volt (V)')
    dims=np.asarray(g.attrs['rect_axis_size'],dtype=np.int64).ravel()
    if dims.size!=2 or np.any(dims<=0): raise ValueError('Invalid rect_axis_size')
    count=math.prod(map(int,dims)); n=fit.n; core=fit.core
    if ds.shape!=(count*n,): raise ValueError(f'{ds.name}: invalid waveform block structure')
    if ds.chunks!=(n,): print('WARNING: chunk size differs from inferred waveform length')
    ids=np.sort(np.random.default_rng(args.seed).choice(count,min(count,args.n_blocks),replace=False))
    name=mod.text(g.attrs['segment_name']); prefix=g.name.rsplit('/',1)[-1]+'_'+name.lower()
    records=[]; waves=[]; pred=[]; res=[]; shifts=[]; invalid=[]
    for i in ids:
        raw=ds[int(i)*n:(int(i)+1)*n]
        try:
            v=mod.calibrate(raw,m); x=v*sensitivity*1e9
            info,_,r,_,p=fit.fit(x)
        except ValueError as exc:
            invalid.append({'block':int(i),'reason':str(exc)}); continue
        shift=info['shift_samples']; group='low' if shift<=4 else 'high' if shift>=8 else 'middle'
        records.append(dict(block=int(i),group=group,mean_voltage_V=float(v.mean()),
                            endpoint_samples=int(np.count_nonzero((raw==m[0])|(raw==m[1]))),**info))
        waves.append(x); pred.append(p[core]); res.append(r); shifts.append(shift)
    if not records: raise ValueError(f'{name}: no valid blocks')
    x=np.asarray(waves); y=np.asarray(pred); r=np.asarray(res); shifts=np.asarray(shifts)
    f,ref_p=spectrum(fit.f[core]); full_f,full_ref=spectrum(fit.f); _,full_p=spectrum(x)
    _,raw_p=spectrum(x[:,core]); _,fit_p=spectrum(y); _,res_p=spectrum(r)
    t,sf,sp,local=local_spectrum(r,core,args.window,args.hop,args.cutoff)
    masks={'all':np.ones(len(r),dtype=bool),'low':shifts<=4,'middle':(shifts>=5)&(shifts<=7),'high':shifts>=8}
    arrays={'frequency_cycles_per_sample':f,'full_frequency_cycles_per_sample':full_f,
            'reference_core_power_nm2':ref_p,'reference_full_power_nm2':full_ref,
            'core_sample_index':core,'local_sample_center':t,'stft_frequency_cycles_per_sample':sf,
            'block_indices':np.array([z['block'] for z in records]),'shift_samples':shifts}
    summaries={}; profiles={}
    for group,mask in masks.items():
        if not mask.any(): summaries[group]={'count':0}; continue
        rg=r[mask]; mean=rg.mean(axis=0); variable=rg-mean
        _,common_p=spectrum(mean); _,vp=spectrum(variable); var_p=vp.mean(axis=0)
        total_p=res_p[mask].mean(axis=0)
        # Exact energy decomposition under a shared linear preprocessing transform.
        if not np.allclose(total_p,common_p+var_p,rtol=1e-9,atol=1e-10): raise RuntimeError('Power decomposition identity failed')
        _,_,cp,ch=local_spectrum(mean[None,:],core,args.window,args.hop,args.cutoff)
        _,_,vps,vh=local_spectrum(variable,core,args.window,args.hop,args.cutoff)
        stft=sp[mask].mean(axis=0); common_local=ch[0]; variable_local=vh.mean(axis=0)
        if not np.allclose(local[mask].mean(axis=0),common_local+variable_local,rtol=1e-9,atol=1e-10): raise RuntimeError('Local decomposition identity failed')
        prof=dict(raw=raw_p[mask].mean(axis=0), fitted=fit_p[mask].mean(axis=0), residual=total_p,
                  common=common_p, variable=var_p, full=full_p[mask].mean(axis=0),
                  stft=stft, stft_variable=vps.mean(axis=0), local=local[mask].mean(axis=0),
                  local_common=common_local, local_variable=variable_local)
        profiles[group]=prof
        for k,p in prof.items(): arrays[f'{group}_{k}']=p
        summaries[group]=dict(count=int(mask.sum()),fraction=float(mask.mean()),
            spectra={k:spectral_stats(f,p) for k,p in prof.items() if k in ('raw','fitted','residual','common','variable')},
            full_waveform_spectrum=spectral_stats(full_f,prof['full']),
            common_fraction_of_residual_ac_power=divide(common_p.sum(),total_p.sum()),
            unwindowed_common_fraction_of_residual_energy=divide(np.mean(mean**2),np.mean(rg**2)),
            local_high_band_peak_sample=float(t[np.argmax(prof['local'])]),
            local_variable_high_band_peak_sample=float(t[np.argmax(prof['local_variable'])]))
    for j,record in enumerate(records):
        record['residual_ac_power_nm2']=float(res_p[j].sum())
        record['residual_high_band_fraction']=divide(res_p[j,f>=args.cutoff].sum(),res_p[j].sum())
    with (out/f'{prefix}_frequency_features.csv').open('w',newline='',encoding='utf-8') as fp:
        writer=csv.DictWriter(fp,fieldnames=list(records[0])); writer.writeheader(); writer.writerows(records)
    np.savez_compressed(out/f'{prefix}_spectra.npz',**arrays)
    fig,ax=plt.subplots(2,2,figsize=(12,8),layout='constrained')
    plot_power(ax[0,0],full_f,full_ref,'Free wave'); plot_power(ax[0,0],full_f,profiles['all']['full'],'Measured')
    ax[0,0].set_title('Full waveform (same length)')
    plot_power(ax[0,1],f,ref_p,'Free wave')
    for k in ('raw','fitted','residual'): plot_power(ax[0,1],f,profiles['all'][k],k)
    ax[0,1].set_title('Common fit core')
    for k in ('residual','common','variable'): plot_power(ax[1,0],f,profiles['all'][k],k)
    ax[1,0].set_title('Residual power decomposition')
    for group,p in profiles.items():
        if group!='all': plot_power(ax[1,1],f,p['residual'],f'{group} (n={summaries[group]["count"]})',color=COLORS[group])
    ax[1,1].set_title('Shift groups: mean residual power')
    for a in ax.flat: a.set(xlabel='Cycles / original sample',ylabel='Power / bin (equiv. nm²)'); a.grid(alpha=.2); a.legend(fontsize=8)
    fig.suptitle(f'{name} — Hann-windowed AC power'); save(fig,out/f'{prefix}_power_spectra.png')
    fig,ax=plt.subplots(2,1,figsize=(11,7),layout='constrained')
    for group,p in profiles.items():
        plot_power(ax[0],f,p['variable'],f'{group} (n={summaries[group]["count"]})',color=COLORS[group])
        ax[1].plot(t,p['local_variable'],label=group,color=COLORS[group])
    ax[0].set(xlabel='Cycles / original sample',ylabel='Power / bin (equiv. nm²)',title='Within-group variable residual spectra')
    ax[1].set(xlabel='Original sample index (frame center)',ylabel='High-band power (equiv. nm²)',title=f'Within-group variable residual: f ≥ {args.cutoff:g} cycles/sample')
    for a in ax: a.grid(alpha=.2); a.legend()
    fig.suptitle(name); save(fig,out/f'{prefix}_group_variability.png')
    present=[k for k in ('all','low','high','middle') if k in profiles]
    fig,ax=plt.subplots(len(present),2,squeeze=False,figsize=(12,3*len(present)),layout='constrained')
    maps=[profiles[k][q] for k in present for q in ('stft','stft_variable')]
    vmax=max(float(np.max(p)) for p in maps); floor=max(vmax*1e-8,1e-15)
    from matplotlib.colors import LogNorm
    norm=LogNorm(vmin=floor,vmax=max(vmax,floor*10))
    for i,k in enumerate(present):
        for j,q in enumerate(('stft','stft_variable')):
            mesh=ax[i,j].pcolormesh(t,sf,np.maximum(profiles[k][q].T,floor),shading='auto',norm=norm)
            ax[i,j].set(title=f'{k} ({summaries[k]["count"]}) — {q}',xlabel='Original sample index (frame center)',ylabel='Cycles/sample')
    fig.colorbar(mesh,ax=ax.ravel().tolist(),label='Mean power / bin (equiv. nm², log scale)'); fig.suptitle(f'{name} — residual STFT (shared scale)')
    save(fig,out/f'{prefix}_residual_stft.png')
    fig,ax=plt.subplots(2,1,figsize=(10,7),layout='constrained')
    for k in ('local','local_common','local_variable'): ax[0].plot(t,profiles['all'][k],label=k)
    ax[0].set(title='Local high-band residual power',xlabel='Original sample index (frame center)',ylabel='Power (equiv. nm²)'); ax[0].legend()
    for k in ('raw','residual','variable'):
        vals=[summaries['all']['spectra'][k]['ideal_lowpass_proxy'][str(d)]['fraction_above_nyquist'] for d in (2,4,8,16)]
        ax[1].plot([2,4,8,16],[np.nan if z is None else 100*z for z in vals],marker='o',label=k)
    ax[1].set(title='Energy above reduced Nyquist (idealized; not reconstruction error)',xlabel='Uniform decimation factor',ylabel='AC power above cutoff (%)',xticks=[2,4,8,16]); ax[1].legend()
    for a in ax: a.grid(alpha=.2)
    fig.suptitle(name); save(fig,out/f'{prefix}_sampling_diagnostics.png')
    print(f'{name}: valid={len(r)}/{len(ids)}, groups='+str({k:v['count'] for k,v in summaries.items()}),flush=True)
    for k,s in summaries.items():
        if s['count']: print(f'  {k}: common residual AC fraction={s["common_fraction_of_residual_ac_power"]}; variable high-band peak sample={s["local_variable_high_band_peak_sample"]}',flush=True)
    return dict(segment=name,requested_blocks=len(ids),valid_blocks=len(r),failed=invalid,groups=summaries,
                endpoint_samples=sum(z['endpoint_samples'] for z in records),boundary_fits=sum(z['boundary_shift'] for z in records),
                reference_core_spectrum=spectral_stats(f,ref_p),reference_full_spectrum=spectral_stats(full_f,full_ref))


def inspect(path,args,mod):
    out=args.output_dir/path.stem; out.mkdir(parents=True,exist_ok=True)
    print(f'\nFile: {path.resolve()}\nFrequency unit: cycles/sample; no verified time axis.',flush=True)
    with h5py.File(path,'r') as h:
        g=h['group_0000']; ref=mod.find_signal(g,'signal_name','WaveMode Free Wave')
        if ref.ndim!=1 or not 8<=ref.size<=10000 or 2*args.max_shift+args.window>ref.size: raise ValueError('Invalid reference or STFT/fit window')
        sensitivity=float(g.attrs['spm_probe_calibration_deflection_sensitivity'])
        if not np.isfinite(sensitivity) or sensitivity<=0: raise ValueError('Invalid sensitivity')
        fit=mod.ReferenceFit(mod.calibrate(ref[()],mod.mapping(ref,'meter (m)'))*1e9,args.max_shift)
        # STFT arrays are deliberately bounded to avoid excessive RAM use.
        max_frames=math.ceil((len(fit.core)-args.window)/args.hop)+1
        if args.n_blocks*max_frames*args.window>12_000_000: raise ValueError('Too many STFT frame elements; reduce --n-blocks or increase --hop')
        segments=[o for o in g.values() if isinstance(o,h5py.Group) and mod.text(o.attrs.get('segment_id','')) in ('scan_forward','scan_backward')]
        if not segments: raise ValueError('No scan segments')
        results=[analyze_segment(s,fit,sensitivity,args,out,mod) for s in segments]
        frequency=g.attrs.get('wavemode_frequency')
        summary=dict(file=str(path.resolve()),seed=args.seed,n_blocks=args.n_blocks,max_shift=args.max_shift,
            reference_samples=fit.n,fit_core=[int(fit.core[0]),int(fit.core[-1])],frequency_unit='cycles/sample',
            wavemode_frequency_metadata_Hz=float(frequency) if frequency is not None and np.isfinite(frequency) else None,
            stft=dict(window=args.window,hop=args.hop,high_band_cutoff_cycles_per_sample=args.cutoff),
            segments=results,limitations=['No measured sampling rate or force reconstruction','Hann-windowed AC power removes weighted DC; not PSD per Hz','Full raw spectrum and core spectra have different frequency grids','Integer-shift fit can leave sub-sample phase residual; fit is not a physical force model','Residual mean/variance decomposition is descriptive; not noise/physics separation','Shift thresholds are not material labels','STFT window smears sample location; end margins excluded','Ideal lowpass energy proxy is not sparse reconstruction error; aliasing and decoder performance need experiments','Group thresholds and selected data are exploratory; independent test files required'])
    write_json(out/'frequency_summary.json',summary); print('Completed:',path.name,flush=True)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--data-dir',type=Path,default=DATASETS/'Polzmer_WMNMA'); p.add_argument('--output-dir',type=Path,default=DATASETS/'figures'/'09_frequency_analysis')
    s=p.add_mutually_exclusive_group(); s.add_argument('--file',type=Path); s.add_argument('--all',action='store_true')
    p.add_argument('--n-blocks',type=int,default=512); p.add_argument('--seed',type=int,default=42); p.add_argument('--max-shift',type=int,default=40)
    p.add_argument('--window',type=int,default=64); p.add_argument('--hop',type=int,default=8); p.add_argument('--cutoff',type=float,default=.05)
    args=p.parse_args()
    if not (1<=args.n_blocks<=10000 and args.seed>=0 and 0<=args.max_shift<=200 and 8<=args.window<=1024 and 1<=args.hop<=args.window and 0<args.cutoff<=.5): p.error('Invalid sampling or STFT settings')
    paths=[args.file] if args.file else sorted(args.data_dir.glob('*.nhf'))
    if not paths: p.error(f'No NHF files found in {args.data_dir}')
    mod=load07()
    for path in paths if args.all else paths[:1]: inspect(path,args,mod)

if __name__=='__main__': main()
