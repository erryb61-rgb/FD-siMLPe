"""Summarize true evaluation JSONs for one configuration over distinct seeds."""
from common import write_json
from exps.fd_simlpe_h36m.config import resolve_path
import argparse
import json
import numpy as np


def main():
    p = argparse.ArgumentParser()
    p.add_argument('results', nargs='+')
    p.add_argument('--output', required=True)
    args = p.parse_args()
    rows = [json.loads(resolve_path(path).read_text(encoding='utf-8')) for path in args.results]
    keys = ['mode','output_length','hidden_dim','num_layers','iterations','substeps','lambda_control',
            'lambda_control_smooth','lambda_velocity','velocity_loss_uses_dt','batch_size','accumulation_steps',
            'learning_rate','learning_rate_after','lr_drop','data_aug','fps']
    if any(any(r['config'][k] != rows[0]['config'][k] for k in keys) or r['split'] != rows[0]['split'] or
           r['protocol'] != rows[0]['protocol'] or r['time_ms'] != rows[0]['time_ms'] for r in rows):
        raise ValueError('Do not pool different configurations or evaluation protocols')
    seeds = [r['config']['seed'] for r in rows]
    if len(set(seeds)) != len(seeds):
        raise ValueError('Duplicate seeds are not independent repetitions')
    def stats(array):
        a = np.asarray(array)
        return dict(mean=a.mean(0).tolist(),sample_std=a.std(0,ddof=1).tolist() if len(a)>1 else None)
    result = dict(seeds=seeds,n=len(rows),time_ms=rows[0]['time_ms'],mpjpe_mm=stats([r['mpjpe_mm'] for r in rows]),
                  per_action_mm={act:stats([r['per_action_mm'][act] for r in rows]) for act in rows[0]['per_action_mm']},
                  source_files=args.results,protocol=rows[0]['protocol'])
    path = resolve_path(args.output)
    path.parent.mkdir(parents=True,exist_ok=True)
    if path.exists():
        raise FileExistsError(path)
    write_json(path,result)
    print(json.dumps(result['mpjpe_mm']))


if __name__ == '__main__':
    main()
