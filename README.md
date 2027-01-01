<p align="center"><img src="figures/banner.png" alt="Brain graphs for autism classification" width="100%"></p>

<p align="center">
  <img alt="Python 3.13" src="https://img.shields.io/badge/Python-3.13-3776AB?logo=python&logoColor=white">
  <img alt="PyTorch 2.11" src="https://img.shields.io/badge/PyTorch-2.11-EE4C2C?logo=pytorch&logoColor=white">
  <img alt="Data: ABIDE-I" src="https://img.shields.io/badge/data-ABIDE--I-0E9F9A">
  <img alt="Test: leave-one-site-out" src="https://img.shields.io/badge/test-leave--one--site--out-3A6EA5">
</p>

<p align="center">
  <a href="report.pdf"><b>Report</b></a> &nbsp;·&nbsp;
  <a href="slides.pdf"><b>Slides</b></a> &nbsp;·&nbsp;
  <a href="brain_graph_autism.ipynb"><b>Notebook with all results</b></a>
</p>

Can a graph neural network recognise autism in a brain scan from a scanner it has never seen? This project turns every resting-state fMRI scan into a series of brain graphs and reads them with a graph attention network (GAT). It is compared with other graph models and with simple models that use no graph, on 884 scans from 20 sites.

## Results

**The graph model works on new scanners, but a simple model works better.** On all 19 test sites the graph model scores above chance, although the scores of the small sites are uncertain. Ridge, a linear classifier that uses no graph, scores higher on average.

<p align="center"><img src="figures/results.png" alt="Macro AUC of ten models with 95% intervals. Ridge 0.753, proposed graph model 0.711, static GAT 0.677" width="92%"></p>

The scores are AUC values, where 0.5 is chance and 1 is perfect. The chart shows the macro AUC, the mean over 19 scanner sites. Each site is tested by a model that never saw that site in training. The smallest site, with 5 scans, is left out of the mean.

<details>
<summary><b>All models and metrics</b></summary>

| Model | Macro AUC | 95% interval | Pooled AUC | Balanced accuracy | Sensitivity | Specificity |
|:--|:-:|:-:|:-:|:-:|:-:|:-:|
| Ridge | **0.753** | 0.714–⁠0.784 | 0.756 | 0.682 | 0.657 | 0.708 |
| Proposed + SVM | 0.749 | 0.713–⁠0.780 | 0.752 | 0.684 | 0.664 | 0.704 |
| Neural network (MLP) | 0.745 | 0.710–⁠0.776 | 0.750 | 0.678 | 0.652 | 0.704 |
| SVM (RBF) | 0.743 | 0.704–⁠0.774 | 0.741 | 0.664 | 0.637 | 0.691 |
| **Proposed: dynamic GAT + temporal attention** | **0.711** | 0.667–⁠0.752 | 0.718 | 0.651 | 0.623 | 0.679 |
| Dynamic GAT, no temporal attention | 0.694 | 0.661–⁠0.728 | 0.707 | 0.651 | 0.623 | 0.679 |
| Proposed + site adversary | 0.690 | 0.651–⁠0.730 | 0.702 | 0.639 | 0.610 | 0.668 |
| Dynamic GCN + temporal attention | 0.683 | 0.647–⁠0.721 | 0.700 | 0.637 | 0.608 | 0.666 |
| Static GAT | 0.677 | 0.648–⁠0.706 | 0.687 | 0.639 | 0.610 | 0.668 |
| Logistic regression (500 links) | 0.670 | 0.629–⁠0.702 | 0.677 | 0.637 | 0.608 | 0.666 |

- **Static** models use one graph for the whole scan, **dynamic** models use one graph per time window.
- **GAT** learns a weight for every neighbour in the graph. **GCN** gives all neighbours the same weight.
- **Site adversary** is an extra training goal that hides the scanner from the model.
- **Proposed + SVM** averages the rankings of the two models.
- **Pooled AUC** is one AUC over all 884 scans, after the scores are ranked within each site. The last three columns also use all 884 scans.

</details>

<details>
<summary><b>Results site by site</b></summary>

<p align="center"><img src="figures/per-site.png" alt="AUC of the proposed model and of ridge on each of the 19 test sites. Ridge is better on 13 of them" width="92%"></p>

</details>

## How it works

<p align="center"><img src="figures/pipeline.png" alt="Six steps: scan, windows, graphs, graph attention, temporal attention, prediction" width="92%"></p>

The graphs are built with fixed rules, and only the network is trained. It is small, with 34,908 parameters.

### From signals to a graph

<p align="center"><img src="figures/window-to-graph.png" alt="Example with six regions: signals in one window, their correlation table and the resulting graph" width="92%"></p>

In every window, each pair of brain regions gets a correlation. Each region then keeps its 60 strongest links, positive or negative.

### Two kinds of attention

<p align="center"><img src="figures/attention.png" alt="Left: attention over the neighbours of one region. Right: attention over the ten windows of a scan" width="92%"></p>

The first attention works inside a window and weighs the neighbours of each region. The second one weighs the ten windows of a scan.

## Why whole sites are left out

<p align="center"><img src="figures/scanner-effect.png" alt="14,939 links differ between scanner sites, 670 between ASD and control. Every site is tested by a model that never saw it" width="92%"></p>

The scanner changes the data far more than the diagnosis does. With random splits, scans from the same scanner end up in both training and test, which makes the test easier. Here every score comes from a site that was left out of training.

## What each part adds

<p align="center"><img src="figures/ablations.png" alt="Change in AUC when a part is added, and AUC for windows of 30, 50, 75 and 100 time points" width="92%"></p>

Time windows, graph attention and temporal attention each raise the score by 0.017 to 0.035. Hiding the scanner from the model (site adversary) lowers it by 0.021. A new random seed alone moves the score by about 0.02, so these effects are hints and not proof. The full model also averages two seeds and the other versions use one, which may help it a little.

## Run it yourself

1. Install the packages. The saved results come from Kaggle, and a CUDA GPU is recommended.

   ```bash
   pip install -r requirements.txt
   ```

2. Get the scans. They belong to [ABIDE-I](https://fcon_1000.projects.nitrc.org/indi/abide/) and come from the [Preprocessed Connectomes Project](http://preprocessed-connectomes-project.org/abide/): CC200 region time series, C-PAC pipeline, band-pass filtered, no global signal regression. Its script [`download_abide_preproc.py`](https://github.com/preprocessed-connectomes-project/abide) downloads them and skips scans with strong head motion.

   ```bash
   python download_abide_preproc.py -d rois_cc200 -p cpac -s filt_noglobal -o data
   ```

3. Make `manifest.csv`, the list of the 884 scans. This gives the same list and the same split as in the saved results.

   <details>
   <summary>Python code</summary>

   ```python
   import pandas as pd
   from sklearn.model_selection import train_test_split

   url = ("https://s3.amazonaws.com/fcp-indi/data/Projects/"
          "ABIDE_Initiative/Phenotypic_V1_0b_preprocessed1.csv")
   df = pd.read_csv(url)
   df = df[(df.FILE_ID != "no_filename") & (df.func_mean_fd < 0.2)]  # little head motion

   man = pd.DataFrame({
       "subject_id": df.SUB_ID,
       "file_id": df.FILE_ID,
       "site_id": df.SITE_ID,
       "label": (df.DX_GROUP == 1).astype(int),  # 1 = ASD, 0 = control
       "timeseries_path": df.FILE_ID + "_rois_cc200.1D",
   })

   # The split is only used in sections 1 to 5: 618 train, 133 val and 133 test scans
   train, rest = train_test_split(man, test_size=0.30, random_state=42, stratify=man.label)
   val, test = train_test_split(rest, test_size=0.50, random_state=42, stratify=rest.label)
   man["split"] = "train"
   man.loc[val.index, "split"] = "val"
   man.loc[test.index, "split"] = "test"
   man.sort_values("file_id").to_csv("manifest.csv", index=False)
   ```

   </details>

4. Open `brain_graph_autism.ipynb`. At the top of the section you want to run, set `RAW_DIR` to the `data` folder, `MANIFEST` to `manifest.csv` and `OUT` to a folder for the results.
5. Run section 6 for the main results. It took about an hour on a Kaggle GPU. Section 7 reads the predictions of section 6, so set `P` there to `all_predictions.csv` in that `OUT` folder.

## What is in this repository

| File | Content |
|:--|:--|
| [`brain_graph_autism.ipynb`](brain_graph_autism.ipynb) | All experiments with their saved results |
| [`report.pdf`](report.pdf) | The full report |
| [`slides.pdf`](slides.pdf) | The presentation |
| [`requirements.txt`](requirements.txt) | Python packages |
| `figures/` | The pictures on this page |

No ABIDE data and no model weights are included.

## Limits

- One dataset (ABIDE-I) and one brain atlas (CC200).
- The scanner correction uses the scans of the left-out site, without their diagnosis.
- The model settings were chosen in earlier experiments on the same scans, so the results of the graph models and the MLP may be slightly optimistic.
- Most sites are small, so the intervals are wide.
- This is a research project and not a diagnostic tool.

## Data and references

The scans come from the Autism Brain Imaging Data Exchange (ABIDE-I) and have their own terms of use. Many thanks to everyone who took part and to the sites that share the data.

- Di Martino A. et al. (2014). The Autism Brain Imaging Data Exchange. *Molecular Psychiatry*. [doi:10.1038/mp.2013.78](https://doi.org/10.1038/mp.2013.78)
- Craddock C. et al. (2013). The Neuro Bureau Preprocessing Initiative: open sharing of preprocessed neuroimaging data and derivatives. *Frontiers in Neuroinformatics*. [doi:10.3389/conf.fninf.2013.09.00041](https://doi.org/10.3389/conf.fninf.2013.09.00041)
- Craddock R.C. et al. (2012). A whole brain fMRI atlas generated via spatially constrained spectral clustering. *Human Brain Mapping*. [doi:10.1002/hbm.21333](https://doi.org/10.1002/hbm.21333)
- Veličković P. et al. (2018). Graph attention networks. *ICLR*. [arXiv:1710.10903](https://arxiv.org/abs/1710.10903)

The report has the full list of references.

## Author

**Atul Sharma**
