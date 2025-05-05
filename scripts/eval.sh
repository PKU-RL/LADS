python -m src.eval --n_episodes 50 --rephrasal --checkpoint_path /path/to/lorel_state_ckpt --seed 69

python -m src.eval --n_episodes 50 --rephrasal --checkpoint_path /path/to/lorel_image_ckpt --seed 69

python -m src.eval --n_episodes 50 --composition --checkpoint_path /path/to/kitchen_state_ckpt --seed 69

python -m src.eval --n_episodes 10 --n_parallel 10 --composition --checkpoint_path /path/to/kitchen_image_ckpt --seed 69