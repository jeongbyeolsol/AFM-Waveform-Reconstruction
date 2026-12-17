"""Fit a shifted/scaled free-wave reference to sampled NHF deflection blocks.

Place in datasets/scripts/. Sample-index domain only. Reference shifts are
non-circular, integer-valued, and fitted on a common interior window. Residual
is unexplained signal, not reconstructed interaction force or isolated noise.
"""
from pathlib import Path
import argparse
import csv
import json
import math

import h5py
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

DATASETS = Path(__file__).resolve().parents[1]
SIGNAL_ID = 'fast_in_deflection_16bit'


def text(x):
    return x.decode('utf-8', errors='replace') if isinstance(x, (bytes, np.bytes_)) else str(x)


def find_signal(group, key, value):
    matches = [d for d in group.values() if isinstance(d, h5py.Dataset)
               and text(d.attrs.get(key, '')) == value]
    if len(matches) != 1:
        raise ValueError(f'{group.name}: expected one {key}={value}, got {len(matches)}')
    return matches[0]


def mapping(ds, unit):
    a = ds.attrs
    if text(a['signal_calibration_unit']) != unit:
        raise ValueError(f'{ds.name}: unexpected calibration unit')
    raw = np.asarray(a['signal_minmax'], dtype=float).ravel()
    phy = np.array([a['signal_calibration_min'], a['signal_calibration_max']], dtype=float)
    if raw.size != 2 or phy.shape != (2,) or not np.isfinite(raw).all() or not np.isfinite(phy).all() or raw[1] <= raw[0] or phy[1] <= phy[0]:
        raise ValueError(f'{ds.name}: invalid calibration range')
    slope = (phy[1] - phy[0]) / (raw[1] - raw[0])
    return float(raw[0]), float(raw[1]), float(slope), float(phy[0] - raw[0]*slope)


def calibrate(raw, m):
    lo, hi, slope, offset = m
    raw = np.asarray(raw, dtype=float)
    if not np.isfinite(raw).all() or np.any((raw < lo) | (raw > hi)):
        raise ValueError('Nonfinite or out-of-range sample; inspect sentinel semantics')
    return raw * slope + offset


class ReferenceFit:
    def __init__(self, reference_nm, max_shift):
        self.f = np.asarray(reference_nm, dtype=float)
        self.n = len(self.f)
        self.shifts = np.arange(-max_shift, max_shift+1)
        self.core = np.arange(max_shift, self.n-max_shift)
        self.index = self.core[None, :] - self.shifts[:, None]
        self.templates = self.f[self.index]
        self.means = self.templates.mean(axis=1)
        self.centered = self.templates - self.means[:, None]
        self.norm2 = np.sum(self.centered**2, axis=1)
        if len(self.core) < 8 or np.any(self.norm2 <= 0):
            raise ValueError('Reference fit window too short or constant')
        self.zero = max_shift

    def fit(self, x):
        # All shifts evaluated on exactly the same observed samples.
        y = x[self.core]
        ym = y.mean()
        yc = y - ym
        total = float(yc @ yc)
        # Positive amplitude constraint avoids inverted reference fits.
        a = np.maximum(0.0, np.einsum('ij,j->i', self.centered, yc)/self.norm2)
        b = ym - a*self.means
        sse = np.maximum(0.0, total - a*a*self.norm2)
        # Prefer the smallest absolute shift on numerical ties.
        candidates = np.flatnonzero(np.isclose(sse, sse.min(), rtol=1e-12, atol=1e-12))
        j = int(candidates[np.argmin(np.abs(self.shifts[candidates]))])
        tau = int(self.shifts[j])
        p0 = a[self.zero]*self.templates[self.zero] + b[self.zero]
        p1 = a[j]*self.templates[j] + b[j]
        r0 = y - p0
        r1 = y - p1
        rmse0 = float(np.sqrt(np.mean(r0*r0)))
        rmse1 = float(np.sqrt(np.mean(r1*r1)))
        # Full overlap for visualization only; no wrapping or extrapolation.
        i = np.arange(self.n)
        valid = (i-tau >= 0) & (i-tau < self.n)
        fit = np.full(self.n, np.nan)
        fit[valid] = a[j]*self.f[i[valid]-tau]+b[j]
        fit0 = a[self.zero]*self.f+b[self.zero]
        info = dict(shift_samples=tau, amplitude_scale=float(a[j]),
                    intercept_equivalent_nm=float(b[j]),
                    unshifted_amplitude_scale=float(a[self.zero]),
                    unshifted_intercept_equivalent_nm=float(b[self.zero]),
                    rmse_unshifted_nm=rmse0, rmse_shifted_nm=rmse1,
                    rmse_reduction_fraction=1-rmse1/rmse0 if rmse0 > 0 else None,
                    r2_shifted=1-float(r1@r1)/total if total > 0 else None,
                    boundary_shift=bool(self.shifts[-1] > 0 and abs(tau)==self.shifts[-1]))
        return info, r0, r1, fit0, fit


def save(fig, path):
    fig.savefig(path, dpi=150)
    plt.close(fig)
    print('Saved:', path)


def profile_summary(e, core, n):
    total = float(e.sum())
    # Top energy concentration is descriptive/in-sample, not a sampling result.
    result = {}
    for q in (0.1, 0.25, 0.5):
        k = max(1, math.ceil(q*len(e)))
        idx = np.argsort(e)[-k:]
        result[f'top_{int(q*100)}pct'] = dict(samples=k, actual_fraction=k/len(e),
            energy_fraction=float(e[idx].sum()/total) if total > 0 else None)
    # Six fixed sample-index intervals, reporting available core points only.
    bins = []
    for group in np.array_split(np.arange(n), 6):
        mask = (core >= group[0]) & (core <= group[-1])
        bins.append(dict(start=int(group[0]), end=int(group[-1]), valid_samples=int(mask.sum()),
                         energy_fraction=float(e[mask].sum()/total) if total > 0 else None))
    result['fixed_intervals'] = bins
    return result


def analyze_segment(group, ref_fit, sensitivity, args, out):
    ds = find_signal(group, 'signal_id', SIGNAL_ID)
    m = mapping(ds, 'volt (V)')
    dims = np.asarray(group.attrs['rect_axis_size'], dtype=np.int64).ravel()
    if dims.size != 2 or np.any(dims<=0):
        raise ValueError('Invalid rect_axis_size')
    count = math.prod(map(int, dims)); n = ref_fit.n
    if ds.ndim != 1 or ds.size != count*n:
        raise ValueError(f'{ds.name}: invalid block structure')
    if ds.chunks != (n,):
        print('WARNING: chunk size differs from block length')
    selected = sorted(np.random.default_rng(args.seed).choice(count, size=min(count,args.n_blocks), replace=False).tolist())
    detail = args.indices if args.indices is not None else sorted(np.random.default_rng(args.seed).choice(count, size=min(count,args.n_curves), replace=False).tolist())
    if any(i<0 or i>=count for i in detail):
        raise ValueError('Plot block index out of range')
    name = text(group.attrs['segment_name'])
    prefix = group.name.rsplit('/',1)[-1]+'_'+name.lower()
    selected_set = set(selected); detail_set = set(detail)
    results = []; detail_results = {}; residual0 = []; residual1 = []
    print(f'\n{name}: {count:,} blocks; statistical sample={len(selected)}, detail={detail}')
    for i in sorted(selected_set | detail_set):
        raw = ds[i*n:(i+1)*n]
        v = calibrate(raw,m)
        # No unknown baseline subtraction; b absorbs offset in equivalent units.
        x = v*sensitivity*1e9
        info,r0,r1,p0,p1 = ref_fit.fit(x)
        info = dict(block=int(i), mean_voltage_V=float(v.mean()), pp_voltage_V=float(np.ptp(v)),
                    endpoint_samples=int(np.count_nonzero((raw==m[0]) | (raw==m[1]))), **info)
        if i in selected_set:
            results.append(info); residual0.append(r0); residual1.append(r1)
        if i in detail_set:
            detail_results[i] = (info,x,p0,p1,r0,r1)
            print(f'  block={i:6d} shift={info["shift_samples"]:+3d} a={info["amplitude_scale"]:.4f} RMSE {info["rmse_unshifted_nm"]:.3f} -> {info["rmse_shifted_nm"]:.3f} nm')
    with (out/f'{prefix}_features.csv').open('w',newline='',encoding='utf-8') as fp:
        writer=csv.DictWriter(fp,fieldnames=list(results[0])); writer.writeheader(); writer.writerows(results)
    with (out/f'{prefix}_detail_features.csv').open('w',newline='',encoding='utf-8') as fp:
        writer=csv.DictWriter(fp,fieldnames=list(results[0])); writer.writeheader(); writer.writerows([detail_results[i][0] for i in detail])
    r0=np.asarray(residual0); r1=np.asarray(residual1); core=ref_fit.core
    e0=np.mean(r0**2,axis=0); e1=np.mean(r1**2,axis=0)
    mean=r1.mean(axis=0); sd=r1.std(axis=0)
    np.savez_compressed(out/f'{prefix}_residual_profile.npz', sample_index=core, block_indices=np.asarray(selected),
        rmse_unshifted_nm=np.sqrt(e0), rmse_shifted_nm=np.sqrt(e1), mean_residual_nm=mean, std_residual_nm=sd)
    i_full=np.arange(n)
    fig, axes=plt.subplots(len(detail),2,squeeze=False,figsize=(12,2.45*len(detail)+0.7),layout='constrained')
    for row,i in enumerate(detail):
        info,x,p0,p1,a,b=detail_results[i]; ax,rx=axes[row]
        ax.plot(i_full,x,label='Measured equiv.',lw=1)
        ax.plot(i_full,p0,label='Affine, no shift',lw=1,alpha=.7)
        ax.plot(i_full,p1,label='Affine + shift',lw=1.1,ls='--')
        rx.plot(core,a,label='No shift',lw=1,alpha=.75)
        rx.plot(core,b,label='Shifted',lw=1.1)
        rx.axhline(0,color='gray',lw=.7)
        ax.set_title(f'Block {i:,} | shift={info["shift_samples"]:+d} | scale={info["amplitude_scale"]:.3f}')
        rx.set_title(f'RMSE {info["rmse_unshifted_nm"]:.2f} → {info["rmse_shifted_nm"]:.2f} nm (core)')
        for p in (ax,rx):
            p.grid(alpha=.2); p.set_xlim(0,n-1)
        ax.set_ylabel('Equivalent nm'); rx.set_ylabel('Residual nm')
    axes[0,0].legend(fontsize=8); axes[0,1].legend(fontsize=8)
    fig.supxlabel('Sample index (no verified time axis)'); fig.suptitle(f'{name} — reference decomposition (offset not absolute displacement)')
    save(fig,out/f'{prefix}_decomposition.png')
    fig, ax=plt.subplots(2,1,figsize=(10,6.5),sharex=True,layout='constrained')
    ax[0].plot(core,np.sqrt(e0),label='Affine, no shift')
    ax[0].plot(core,np.sqrt(e1),label='Affine + shift'); ax[0].set_ylabel('Across-block RMS (nm)'); ax[0].legend()
    ax[1].plot(core,mean,label='Mean residual')
    ax[1].fill_between(core,mean-sd,mean+sd,alpha=.2,label='Mean ± across-block SD')
    ax[1].axhline(0,color='gray',lw=.7); ax[1].legend(); ax[1].set_ylabel('Residual (nm)'); ax[1].set_xlabel('Sample index')
    for p in ax: p.grid(alpha=.2); p.set_xlim(0,n-1)
    fig.suptitle(f'{name} — residual profile, {len(selected)} random blocks (common interior only)')
    save(fig,out/f'{prefix}_residual_profile.png')
    rms0=np.array([r['rmse_unshifted_nm'] for r in results]); rms1=np.array([r['rmse_shifted_nm'] for r in results])
    taus=np.array([r['shift_samples'] for r in results]); edges=np.arange(-args.max_shift-.5,args.max_shift+1.5,1)
    fig, ax=plt.subplots(1,2,figsize=(10,4),layout='constrained')
    ax[0].hist(taus,bins=edges); ax[0].set(xlabel='Shift (samples)',ylabel='Blocks',title='Fitted shift distribution')
    ax[1].scatter(rms0,rms1,s=8,alpha=.45); lim=max(float(rms0.max()),float(rms1.max()),1e-9); ax[1].plot([0,lim],[0,lim],ls='--',color='gray'); ax[1].set(xlabel='Unshifted RMSE (nm)',ylabel='Shifted RMSE (nm)',title='Paired fit comparison')
    save(fig,out/f'{prefix}_fit_statistics.png')
    summary=dict(segment=name,total_blocks=count,random_blocks=len(selected),detail_blocks=detail,
        core_start=int(core[0]),core_end=int(core[-1]),median_rmse_unshifted_nm=float(np.median(rms0)),
        median_rmse_shifted_nm=float(np.median(rms1)),mean_shift_samples=float(taus.mean()),
        shift_min=int(taus.min()),shift_max=int(taus.max()),boundary_shift_fraction=float(np.mean([r['boundary_shift'] for r in results])),
        shifted_residual_profile=profile_summary(e1,core,n))
    print(f'  median RMSE: {np.median(rms0):.4g} -> {np.median(rms1):.4g} nm; boundary shifts: {summary["boundary_shift_fraction"]:.2%}')
    print('  top 25% core samples energy fraction:',summary['shifted_residual_profile']['top_25pct']['energy_fraction'])
    return summary


def inspect_file(path,args):
    out=args.output_dir/path.stem; out.mkdir(parents=True,exist_ok=True)
    print(f'\nFile: {path.resolve()}')
    with h5py.File(path,'r') as f:
        g=f['group_0000']; ref=find_signal(g,'signal_name','WaveMode Free Wave')
        if ref.ndim!=1 or not 8<=ref.size<=10000 or 2*args.max_shift+8>ref.size:
            raise ValueError('Invalid reference length or max shift')
        sensitivity=float(g.attrs['spm_probe_calibration_deflection_sensitivity'])
        if not np.isfinite(sensitivity) or sensitivity<=0: raise ValueError('Invalid sensitivity')
        fit=ReferenceFit(calibrate(ref[()],mapping(ref,'meter (m)'))*1e9,args.max_shift)
        groups=[o for o in g.values() if isinstance(o,h5py.Group) and text(o.attrs.get('segment_id','')) in ('scan_forward','scan_backward')]
        if not groups: raise ValueError('No scan segments')
        summary=dict(file=str(path.resolve()),max_shift=args.max_shift,seed=args.seed,reference_samples=fit.n,
            sensitivity_m_per_V=sensitivity,fit_model='x[i] = a*f[i-tau] + b, a>=0; integer non-circular shift; same interior for all candidates',
            limitations=['Residual includes unexplained physical signal, model mismatch and noise','No time, force, baseline or spatial registration','In-sample residual energy concentration is not validated sampling utility','Edge samples excluded from aggregate profiles','Reference phase and amplitude may themselves contain material information'],
            segments=[analyze_segment(s,fit,sensitivity,args,out) for s in groups])
    with (out/'decomposition_summary.json').open('w',encoding='utf-8') as fp: json.dump(summary,fp,indent=2,allow_nan=False)
    print('Completed:',path.name)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--data-dir',type=Path,default=DATASETS/'Polzmer_WMNMA')
    p.add_argument('--output-dir',type=Path,default=DATASETS/'figures'/'07_waveform_decomposition')
    s=p.add_mutually_exclusive_group(); s.add_argument('--file',type=Path); s.add_argument('--all',action='store_true')
    p.add_argument('--n-blocks',type=int,default=512,help='Uniform random blocks per segment for profiles')
    p.add_argument('--n-curves',type=int,default=6,help='Detailed plots per segment, same selection as step 06')
    p.add_argument('--seed',type=int,default=42); p.add_argument('--indices',type=int,nargs='+',help='Explicit detailed plot indices only')
    p.add_argument('--max-shift',type=int,default=40,help='Maximum integer shift in samples')
    args=p.parse_args()
    if not 1<=args.n_blocks<=10000 or not 1<=args.n_curves<=20 or args.seed<0 or not 0<=args.max_shift<=200 or (args.indices is not None and (len(args.indices)>20 or len(set(args.indices))!=len(args.indices))): p.error('Invalid sample count, seed, indices or max shift')
    paths=[args.file] if args.file else sorted(args.data_dir.glob('*.nhf'))
    if not paths: p.error(f'No NHF files in {args.data_dir}')
    for path in paths if args.all else paths[:1]: inspect_file(path,args)

if __name__=='__main__': main()
