# `pikmeans` examples: graphene and diamond

This directory contains example workflows demonstrating the use of `pikmeans` for graphene and diamond.

## Running the examples

The examples are organized into separate directories for each material:

- **Graphene:** `graphene/dataset_0.20`
- **Diamond:** `diamond/dataset_0.20`

To run either example, navigate to the corresponding directory and execute:

```bash
./run_pikmeans.sh
```

With the settings defined in each script, `pikmeans` generates a pool of 100,000 candidate configurations with a maximum atomic displacement of 0.2 Å. It then selects 200 representative structures, which are saved to `selected.extxyz`.

After the selection process, a plotting script generates a figure summarizing the configurational analysis, including:

- **(a)** PCA projection of the 100,000 candidate configurations, colored according to their cluster assignments.
- **(b)** Configurational density of the candidate ensemble and distribution of the selected representatives.
- **(c)** Population of the 200 clusters, with the mean cluster population and standard deviation indicated by the dashed line and shaded region, respectively.
- **(d)** Cumulative distribution of the distances between configurations and their assigned cluster centroids.
- **(e)** Individual PCA projections of the 200 clusters, with configurations colored according to their cluster assignments and the selected representative indicated by a cyan star.