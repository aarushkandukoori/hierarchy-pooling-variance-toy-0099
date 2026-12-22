# How Much Pooling Across a Noisy Geographic Hierarchy Helps Each Level

On a synthetic three-level tree with Gaussian noise at every node, the demo measures how much variance is left when each estimate pools every measurement in the tree, across budget splits and fanouts.

Inspired by Ghazi et al., Denoising the US Census: Succinct block hierarchical regression (arXiv:2603.10099). This is a small toy illustration on synthetic data. It is not a reproduction of the paper,
it does not use the paper's data, and it says nothing about the paper's own results.

Project page: https://aarushkandukoori.github.io/hierarchy-pooling-variance-toy-0099/

## Run it

    pip install numpy matplotlib
    python3 src/run_demo.py

It generates its own synthetic data with fixed seeds, runs in under a minute, prints a summary and writes
`results/results.json` and `results/figure.png`. Two runs give identical numbers.

## What it showed (synthetic data, one toy setup)

| result | value |
|---|---|
| Leaf variance ratio, 2 children, leaf share 0.5 | 0.725 |
| Leaf variance ratio, 50 children, leaf share 0.5 | 0.9807 |
| Middle variance ratio, 2 children, leaf share 0.5 | 0.45 |
| Middle variance ratio, 50 children, leaf share 0.5 | 0.8552 |
| Leaf variance ratio, 10 children, leaf share 0.2 | 0.9042 |
| Middle variance ratio, 10 children, leaf share 0.8 | 0.4989 |
| Exact leaf ratio, 10 children, leaf share 0.5 | 0.9149 |
| Simulated leaf ratio, 10 children, leaf share 0.5 | 0.9142 |
| Exact middle ratio, 10 children, leaf share 0.5 | 0.7428 |
| Simulated middle ratio, 10 children, leaf share 0.5 | 0.7401 |
| Monte Carlo trials (count) | 2000 |
| Random seed used for the simulation | 20261222 |

- In this toy tree with the leaf level getting a 0.5 share of the budget and 2 children per middle node, pooling all measurements brought the leaf variance ratio to 0.725 and the middle-level ratio to 0.450.
- As the number of children per node grew to 50, the gain shrank. The leaf ratio rose to 0.981 and the middle ratio rose to 0.855.
- With 10 children per node, raising the leaf share from 0.2 to 0.8 moved the middle-level ratio from 0.847 down to 0.499, while the leaf ratio changed only from 0.904 to 0.940.
- A Monte Carlo check with 2000 trials closely matched the exact values (for example, middle ratio 0.743 exact and 0.740 simulated at share 0.5), and the closed form matched a dense GLS inverse to within 3.6e-15.

## Limits

- This is a toy illustration on synthetic data the code generates, with one small tree shape (1 root, 8 middle nodes) and Gaussian noise only. It uses none of the paper's data.
- The Monte Carlo check uses a single fixed seed and only three budget splits at one fanout, so it is a sanity check, not a broad study.
- It is not a test or reproduction of the paper's method or results. It only illustrates the general idea of pooling across levels.

## Proposal

A one-page proposal for a small follow-up project is in `docs/proposal.pdf`.

## License

MIT. Made by Aarush Kandukoori, Carnegie Mellon University. Contact: akanduko@andrew.cmu.edu
