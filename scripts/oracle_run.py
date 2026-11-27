"""Fresh BART ESPIRiT oracle experiment. All numerical outputs are saved per slice."""
import argparse
import csv
import hashlib
import json
import os
from pathlib import Path
import subprocess
import xml.etree.ElementTree as ET

import h5py
import numpy as np


def write_cfl(path, array):
    path.with_suffix('.hdr').write_text('# Dimensions\n' + ' '.join(map(str, array.shape)) + '\n')
    np.asarray(array, np.complex64).ravel(order='F').tofile(path.with_suffix('.cfl'))


def read_cfl(path):
    dims = list(map(int, path.with_suffix('.hdr').read_text().splitlines()[1].split()))
    return np.fromfile(path.with_suffix('.cfl'), np.complex64).reshape(dims, order='F').squeeze()


def crop(image):
    h, w = image.shape
    return image[(h-320)//2:(h-320)//2+320, (w-320)//2:(w-320)//2+320]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--bart', required=True)
    parser.add_argument('--data', required=True)
    parser.add_argument('--out', required=True)
    parser.add_argument('--start', type=int, default=0)
    parser.add_argument('--stop', type=int, default=17)
    args = parser.parse_args()
    output = Path(args.out).resolve()
    output.mkdir(parents=True, exist_ok=True)
    env = dict(os.environ, OMP_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1', BART_FFTW_THREADS='1')
    for source in sorted(Path(args.data).glob('*.h5'))[args.start:args.stop]:
        folder = output / source.stem
        folder.mkdir(exist_ok=True)
        def bart(*command):
            with (folder / 'commands.log').open('a') as log:
                log.write(' '.join(map(str, command)) + '\n')
                log.flush()
                subprocess.run([args.bart, *map(str, command)], check=True, stdout=log, stderr=log, env=env)
        with h5py.File(source) as handle:
            kspace = handle['kspace'][0]
            reference = handle['reconstruction_rss'][0]
            header = ET.fromstring(handle['ismrmrd_header'][()])
        for element in header.iter():
            element.tag = element.tag.split('}')[-1]
        limits = header.find('.//encodingLimits/kspace_encoding_step_1')
        coils, height, width = kspace.shape
        left = width//2 - int(limits.findtext('center'))
        lo = left + int(limits.findtext('minimum', '0'))
        hi = left + int(limits.findtext('maximum')) + 1
        acs = np.arange(width//2-16, width//2+16)
        if not (0 <= lo <= acs[0] < acs[-1] < hi <= width):
            raise ValueError('Invalid encoding limits or ACS')
        seed = 20261122 + int.from_bytes(hashlib.sha256(source.name.encode()).digest()[:4], 'little')
        rng = np.random.default_rng(seed)
        total = round((hi-lo)/4)
        mask = np.zeros(width, bool)
        mask[acs] = True
        mask[rng.choice(np.setdiff1d(np.arange(lo, hi), acs), total-32, replace=False)] = True
        measured = kspace * mask
        scale = np.sqrt(np.sum(abs(measured)**2)/(coils*height*total))
        measured = measured / scale
        write_cfl(folder/'kspace', measured.transpose(1,2,0)[:,:,None,:])
        write_cfl(folder/'mask', np.broadcast_to(mask, (height,width)).copy())
        np.save(folder/'mask.npy', mask)
        bart('ecalib', '-r', '32', '-k', '6', '-t', '0.001', '-c', '0.95', '-m', '1', folder/'kspace', folder/'maps')
        maps = read_cfl(folder/'maps')
        coil_images = np.fft.fftshift(np.fft.ifft2(np.fft.ifftshift(measured, axes=(-2,-1)), norm='ortho'), axes=(-2,-1))
        adjoint = np.sum(maps.conj()*coil_images.transpose(1,2,0), axis=2)
        write_cfl(folder/'adjoint', adjoint)
        bart('wavelet', '-H', '3', folder/'adjoint', folder/'wavelet_adjoint')
        upper = float(abs(read_cfl(folder/'wavelet_adjoint')).max())
        bart('wavelet', '-H', '-a', '3', height, width, folder/'wavelet_adjoint', folder/'wavelet_inverse')
        inverse_error = float(np.linalg.norm(read_cfl(folder/'wavelet_inverse')-adjoint)/np.linalg.norm(adjoint))
        if inverse_error > 1e-5:
            raise RuntimeError('Wavelet adjoint/inverse check failed')
        rows = []
        def evaluate(lam, iterations, stage):
            destination = folder/f'recon_{stage}_{len(rows):03d}'
            bart('pics', '--fista', '--wavelet', 'haar', '-n', '-w', '1', '-s', '0.9', '-i', iterations, '-R', f'W:3:0:{lam:.10g}', '-p', folder/'mask', folder/'kspace', folder/'maps', destination)
            image = read_cfl(destination)
            nmse = float(np.sum((crop(abs(image))*scale-reference)**2)/np.sum(reference**2))
            row = dict(stage=stage, iterations=iterations, lam=lam, rho=lam/upper, nmse=nmse, reconstruction=destination.name)
            rows.append(row)
            with (folder/'curve.csv').open('w', newline='') as handle:
                writer = csv.DictWriter(handle, fieldnames=list(row))
                writer.writeheader()
                writer.writerows(rows)
            print(source.stem, stage, f'lambda={lam:.6g} NMSE={nmse:.7g}', flush=True)
            return row
        coarse = [evaluate(float(lam),100,'coarse') for lam in np.geomspace(upper*1e-5,upper,20)]
        zero = evaluate(0.,1000,'zero')
        index = int(np.argmin([row['nmse'] for row in coarse]))
        lower = coarse[max(0,index-1)]['lam']
        higher = coarse[min(19,index+1)]['lam']
        refined = [evaluate(float(lam),200,'refined') for lam in np.geomspace(lower,higher,10)]
        unique = {round(row['lam']/upper, 12): row for row in coarse+refined}
        ranked = sorted(unique.values(), key=lambda row: row['nmse'])[:5]
        shortlist = [evaluate(row['lam'],400,'shortlist') for row in ranked]
        finalists = [evaluate(row['lam'],1000,'final') for row in sorted(shortlist,key=lambda row: row['nmse'])[:3]]
        winner = min(finalists+[zero],key=lambda row:row['nmse'])
        info = dict(file=source.name, seed=seed, scale=float(scale), lambda_max=upper, inverse_error=inverse_error, encoded_lines=hi-lo, retained_lines=total, actual_acceleration=(hi-lo)/total, coarse_boundary=index in (0,19), winner=winner, zero_nmse=zero['nmse'])
        (folder/'summary.json').write_text(json.dumps(info,indent=2))


if __name__ == '__main__':
    main()
