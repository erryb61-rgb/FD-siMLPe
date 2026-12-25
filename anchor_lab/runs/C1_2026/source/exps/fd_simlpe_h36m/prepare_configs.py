"""Write candidate configurations only; never launch training."""
from common import write_json
from exps.fd_simlpe_h36m.config import DEFAULT, resolve_path


def main():
    directory = resolve_path('exps/fd_simlpe_h36m/configs')
    directory.mkdir(parents=True, exist_ok=True)
    candidates = []
    def add(name, **changes):
        cfg = dict(DEFAULT, **changes)
        cfg['output_dir'] = f'runs/fd_simlpe_h36m/{name}'
        path = directory/f'{name}.json'
        if path.exists():
            raise FileExistsError(path)
        write_json(path,cfg)
        candidates.append(name)
    for seed in (888,304,2026):
        for mode in ('baseline','geometry','lie','free_control','damping','potential','full'):
            add(f'{mode}_seed{seed}',mode=mode,seed=seed)
        for mode in ('baseline','full'):
            add(f'{mode}_direct25_seed{seed}',mode=mode,seed=seed,output_length=25)
    for value in (0.,1e-7,1e-5):
        add(f'full_control{value:g}_seed888',lambda_control=value)
        add(f'full_smooth{value:g}_seed888',lambda_control_smooth=value)
    write_json(directory/'manifest.json',dict(status='CANDIDATES_ONLY_NOT_EXECUTED',experiments=candidates,
               selection='S11 validation; freeze choices before S5 testing',
               initial_pair=['baseline_seed888','full_seed888']))
    print(f'Prepared {len(candidates)} configurations. No training launched.')


if __name__ == '__main__':
    main()
