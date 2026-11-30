"""Profile the original SDDE training input pipeline, without updating weights.

Run through profile_training_fft2cnn.sh on the cluster. Each configuration runs
in a fresh process. Timings include synchronized TensorFlow preprocessing.
"""
import argparse
import csv
import hashlib
import json
import os
from pathlib import Path
import platform
import resource
import time


def summarize(folder):
    rows = []
    for path in sorted(folder.glob('dt*_threads*.json')):
        data = json.loads(path.read_text())
        row = dict(dt=data['dt'], threads=data['threads'], batch_size=data['batch_size'])
        for key in data['batches'][0]:
            values = sorted(batch[key] for batch in data['batches'])
            row[key + '_mean'] = sum(values) / len(values)
            row[key + '_median'] = values[len(values)//2] if len(values)%2 else (values[len(values)//2-1]+values[len(values)//2])/2
        row['peak_process_rss_mib'] = data['peak_process_rss_mib']
        rows.append(row)
    if not rows:
        raise RuntimeError('No completed profiles found')
    rows.sort(key=lambda row: (row['dt'], row['threads']))
    with (folder/'summary.csv').open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader(); writer.writerows(rows)
    print('dt       threads  prepare   cast64    Julia     bridge    convert   FFT       total(s)  peak MiB')
    for r in rows:
        print(f"{r['dt']:<8g} {r['threads']:>7} " + ' '.join(f"{r[k+'_mean']:9.4f}" for k in
              ['prepare_s','cast64_s','julia_s','bridge_s','convert_s','fft_s','total_s']) + f" {r['peak_process_rss_mib']:9.0f}")
    expected = {(dt, nt) for dt in [.1,.025,.01] for nt in [1,2,4,8,16]}
    missing = expected - {(r['dt'], r['threads']) for r in rows}
    print('Missing default configurations:', sorted(missing))
    print('Julia time includes solver allocations and GC; bridge = call wall time minus Julia timer.')
    print('Peak RSS covers the entire process, including initialization and validation.')
    print('Saved:', folder/'summary.csv')


def profile(args):
    import numpy as np
    from sdde_model import init_julia
    init_julia()
    from sdde_model import solar_dynamo as solar
    from train_ENCAfft2CNN_model3 import tf, timeseries_to_fourier_log_amplitude
    from src.generators import DataGenerator_SolarDynamo_SDDE_Canonical
    # Initialize canonical Julia definitions and verify wrapper availability.
    dt = args.dt
    ninc = round(471 / dt)
    if not np.isclose(ninc * dt, 471) or not np.isclose(round(1/dt)*dt, 1):
        raise ValueError('Step must divide both the simulation and sampling intervals')
    gen = DataGenerator_SolarDynamo_SDDE_Canonical(
        Tobs=271, Twarmup=200, dt=dt, saveat=1., model='original',
        sigma_lims=(.005,.05))
    def prepare(seed):
        # Separate deterministic streams give identical parameters across dt and
        # identical inputs across thread counts. Mirrors the generator's row loop.
        gen.prng = np.random.RandomState(seed)
        rng = np.random.RandomState(seed+100000)
        params, noises = [], []
        for _ in range(args.batch_size):
            params.append(gen._sample_theta())
            noises.append(rng.normal(size=ninc).astype(np.float32))
        return np.asarray(params, dtype=np.float64), np.stack(noises)

    theta, eps = prepare(1900)
    reference = solar.sn_from_noise_batch(theta, eps, Twarmup=200, Tobs=271, dt=dt, saveat=1.)
    jl = solar.jl
    jl.seval('''function enca_profile_batch(theta, eps, dt)
        @timed sn_from_noise_batch(theta, eps; Twarmup=200, Tobs=271,
                                   dt=dt, saveat=1.0, threaded=true)
    end''')
    timed = jl.enca_profile_batch(theta, np.asarray(eps,dtype=np.float64), dt)
    np.testing.assert_allclose(np.asarray(timed.value), reference, rtol=0, atol=0)
    serial = solar.sn_from_noise_batch(theta[:2],eps[:2],Twarmup=200,Tobs=271,dt=dt,saveat=1.,threaded=False)
    np.testing.assert_allclose(reference[:2],serial,rtol=1e-12,atol=1e-12)
    del reference, serial, timed, theta, eps
    batches=[]
    for i in range(args.warmup+args.repeats):
        start=time.perf_counter()
        theta,eps=prepare(2000+i)
        prepared=time.perf_counter()
        eps64=np.asarray(eps,dtype=np.float64)
        cast=time.perf_counter()
        result=jl.enca_profile_batch(theta,eps64,dt)
        solved=time.perf_counter()
        y=np.asarray(result.value,dtype=np.float32)
        params=theta.astype(np.float32)
        noise=eps[:,round(200/dt)::round(1/dt)][:,:271,None].astype(np.float32)
        converted=time.perf_counter()
        x=timeseries_to_fourier_log_amplitude(tf.convert_to_tensor(y[...,None]),100,window='Hann')
        p=tf.convert_to_tensor(params); n=tf.convert_to_tensor(noise)
        xnp=x.numpy(); p.numpy(); n.numpy()
        finished=time.perf_counter()
        assert y.shape==(args.batch_size,271) and noise.shape==(args.batch_size,271,1)
        assert np.isfinite(xnp).all()
        row=dict(prepare_s=prepared-start,cast64_s=cast-prepared,julia_s=float(result.time),
                 bridge_s=(solved-cast)-float(result.time),convert_s=converted-solved,
                 fft_s=finished-converted,total_s=finished-start,
                 julia_gc_s=float(result.gctime),julia_allocated_mib=float(result.bytes)/1024**2)
        if i>=args.warmup: batches.append(row)
        print(f'dt={dt} batch {i+1}/{args.warmup+args.repeats}: {row}',flush=True)
        del y,params,noise,eps,eps64,theta,result,x,xnp,p,n
    rss=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    report=dict(dt=dt,threads=int(jl.seval('Threads.nthreads()')),batch_size=args.batch_size,
                excluded_warmup_batches=args.warmup,repeats=args.repeats,batches=batches,
                peak_process_rss_mib=rss/(1024**2 if platform.system()=='Darwin' else 1024),
                host=platform.node(),platform=platform.platform(),tensorflow_version=tf.__version__,
                julia_version=str(jl.seval('VERSION')),devices=[d.name for d in tf.config.list_physical_devices()],
                cpu_affinity=sorted(os.sched_getaffinity(0)) if hasattr(os,'sched_getaffinity') else None,
                solver_source=str(solar.__file__),solver_sha256=hashlib.sha256(Path(solar.__file__).read_bytes()).hexdigest(),
                validation='Exact agreement with public batch API; first two rows match serial solver',
                method='Original model, Tobs=271, warmup=200, batch inputs fixed across thread counts; same theta across dt. No network update.')
    args.output.parent.mkdir(parents=True,exist_ok=True)
    args.output.write_text(json.dumps(report,indent=2))
    print('Saved',args.output,flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--dt',type=float,default=.1)
    parser.add_argument('--batch-size',type=int,default=300)
    parser.add_argument('--warmup',type=int,default=2)
    parser.add_argument('--repeats',type=int,default=7)
    parser.add_argument('--output',type=Path)
    parser.add_argument('--summarize',type=Path)
    args=parser.parse_args()
    if args.summarize: summarize(args.summarize)
    else:
        if args.output is None or min(args.batch_size,args.repeats)<1 or args.warmup<0:
            parser.error('Supply --output, positive batch size/repeats, and nonnegative warmup')
        if args.output.exists(): parser.error('Output already exists; choose a fresh path')
        profile(args)
