"""Apply two fixed likelihood quadratures to an already generated cohort."""
import argparse
import hashlib
import json
from pathlib import Path
import numpy as np
from src.evaluation.single_likelihood import build_bank,predict


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--input',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--native-scenario',choices=['A','B','C'])
    p.add_argument('--cap-b',type=float)
    p.add_argument('--cap-c',type=float)
    p.add_argument('--seed',type=int,required=True)
    args=p.parse_args()
    if args.output.exists(): raise FileExistsError(args.output)
    with np.load(args.input,allow_pickle=False) as data:
        ids=data['trajectory_id'].copy()
        if args.native_scenario:
            raw=data['windows'][:,:,:3]
            counts=np.rint((raw+1)*500).astype(np.int16)
            if not np.allclose(raw,2*counts/1000-1,atol=1e-6):
                raise ValueError('input means do not represent 1000 binomial shots')
            cohorts=[(args.native_scenario,counts,args.cap_b)]
        else:
            cohorts=[('B',data['counts_B'].copy(),args.cap_b),('C',data['counts_C'].copy(),args.cap_c)]
    if any(cap is None for _,_,cap in cohorts): raise ValueError('missing cap')
    result={'trajectory_id':ids,'cohort_seed':np.int64(args.seed)}
    for channel,counts,_ in cohorts:
        result['counts_'+channel+'_sha256']=np.array(hashlib.sha256(np.ascontiguousarray(counts).tobytes()).hexdigest())
    for seed,suffix in [(20262031,''),(20262032,'_alt')]:
        bank=build_bank(seed,scenario=args.native_scenario or 'matched')
        for channel,counts,cap in cohorts:
            value,ess=predict(counts,channel,cap,bank)
            result['likelihood_'+channel+suffix]=value
            result['ess_'+channel+suffix]=ess
    np.savez_compressed(args.output,**result)

if __name__=='__main__': main()
