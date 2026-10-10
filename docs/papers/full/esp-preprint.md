# Ensemble Spectral Prediction (ESP) model for metabolite annotation

Source: https://arxiv.org/html/2203.13783v1 (preprint of ESP; fetched 2026-10-09; converted from HTML, references and boilerplate dropped)

This manuscript was compiled on August 24, 2026

DOI: www.pnas.org/cgi/doi/10.1073/pnas.XXXXXXXXXX

###### Abstract

A key challenge in metabolomics is annotating measured spectra from a biological sample with chemical identities. Currently, only a small fraction of measurements can be assigned identities. Two complementary computational approaches have emerged to address the annotation problem: mapping candidate molecules to spectra, and mapping query spectra to molecular candidates. In essence, the candidate molecule with the spectrum that best explains the query spectrum is recommended as the target molecule. Despite candidate ranking being fundamental in both approaches, no prior works utilized *rank learning* tasks in determining the target molecule. We propose a novel machine learning model, Ensemble Spectral Prediction (ESP), for metabolite annotation. ESP takes advantage of prior neural network-based annotation models that utilize multilayer perceptron (MLP) networks and Graph Neural Networks (GNNs). Based on the ranking results of the MLP and GNN-based models, ESP learns a weighting for the outputs of MLP and GNN spectral predictors to generate a spectral prediction for a query molecule. Importantly, training data is stratified by molecular formula to provide candidate sets during model training. Further, baseline MLP and GNN models are enhanced by considering peak dependencies through multi-head attention mechanism and multi-tasking on spectral topic distributions. ESP improves average rank by 41% and 30% over the MLP and GNN baselines, respectively, demonstrating remarkable performance gain over state-of-the-art neural network approaches. We show that annotation performance, for ESP and other models, is a strong function of the number of molecules in the candidate set and their similarity to the target molecule.

###### Keywords:

Mass spectrometry

$|$

Machine Learning

$|$

Deep Learning

$|$

Metabolite Annotation

$|$

Graph Neural Network

$|$

Spectra Prediction

lead-author: Li

corresponding-author: ^1To whom correspondence should be addressed. E-mail: soha.hassoun@tufts.edu

Nontargeted tandem mass spectrometry is a powerful approach to characterize small molecules produced in cells, tissues, and other biological systems. Unlike genomics that specify the cell’s capabilities, metabolites are direct products of enzymatic reactions and provide an accurate functional readout of cellular state [(1, 2)]. So far, metabolomics studies have identified disease biomarkers, elucidated biochemical changes associated with drug responses, created opportunities for personalized medicine, and analyzed relationships between diet and health [(3, 4, 5, 6)]. Importantly, the ability to collect thousands of measurements on the sample-under-study promises to broadly profile the metabolome and revolutionize phenotyping and advancing biological discovery.

A key challenge in metabolomics is the ”annotation” problem, where measured spectra are assigned chemical identities. Currently, only a small fraction of measured spectra is annotated [(7)]. As spectral libraries are limited and experimental exploration is costly and time-consuming, computational approaches have emerged as an effective complementary alternative [(8)]. Translating between molecular and spectral views have given rise to spectrum-to-molecule and molecule-to-spectrum approaches. In the first approach, a query spectra is mapped to a molecular structure or properties. CSI:FingerID [(9)] predicts properties molecular fingerprints for a set of candidate molecules, and then ranks the query spectra against the predictions. MassGenie [(10)] casts the spectrum-to-molecule problem as a translation problem from binned mass spectral peaks to a SMILES string using the deep-learning transformer model [(11)]. MassGenie then uses a variational autoencoder to generate de novo candidate molecules that are ’close’ in the chemical space. In the second approach, spectra is predicted for candidate molecules that match to the chemical formula of the measured spectra. The candidate spectra are then ranked against the query spectra based on spectral similarity. The candidate molecule with the highest scoring spectra is then assigned as the identity of the query spectra. Example approaches include MetFrag [(12)], CFM-ID [(13)], and our recent Graph Neural Network-based (GNNs) method [(14)]. None of the prior works, however, regardless of approach, utilize *learning* tasks to distinguish the ranking of the candidates against the query.

We provide in this paper a conceptual framework and an accompanying deep-learning approach for solving the molecule-to-spectrum problem. The problem is conceptually examined as three subproblems (Fig. 1): 1) representation learning of candidate molecules, 2) mapping candidates to their corresponding spectra, and 3) learning to rank the predictions of the candidate molecules against the measured spectra. Learning molecular representations, as opposed to fixed fingerprints, allows for flexible representations that may lead to improved top ranked candidate predictions. Mapping from candidates to spectra is a translation task. Neural network models excel at learning such tasks. Learning to rank candidates however is a challenging task as it implies, at an initial glance, the need for molecular candidate sets and their spectra as training data. Importantly, this conceptual framework can also applied to the spectrum-to-molecule problem (Supplementary Fig. S1), where the ranking can be learned on preselected molecular candidates or on de novo candidates.

To implement this framework, we present in this paper a novel molecule-to-spectrum neural-network based ensemble model, referred to as Ensemble Spectral Prediction (ESP). The ensemble model utilizes both MLP and GNN-based spectral predictions as each can outperform the other for differing molecules. Spectral predictions using MLP and GNN approaches are enhanced by using multi-head attention mechanism to capture dependencies among spectral peaks. Multi-tasking on additional data (spectral topic labels obtained using LDA (Latent Dirichlet Allocation [(15, 16)]) is used to further improve MLP and GNN spectral predictions. Importantly, we circumvent solving the challenging problem of retrieving candidate molecules (and their spectra) for our training data. Instead, we partition the molecules in the training set based on their chemical formulas and *learn*, based on *ranking* results, how to combine the MLP and GNN-based spectral predictions to improve spectral prediction. Measuring performance using average rank and rank@k on rank learning through the ESP model shows remarkable gain over existing neural-network approaches.

> Figure 1: A conceptual framework for solving the three subproblems involved in the molecule-to-spectrum annotation problem: (1) representation learning of molecules, (2) spectra prediction from latent representation vectors, and (3) ranking of candidate spectra against query spectrum using spectral similarity.

> Figure 2: **The Ensemble Spectra Prediction (ESP) model has two phases.** **Phase 1.** Molecular encoding using GNN and MLP followed by spectra prediction enhancement using multi-head attention to capture spectral dependencies and using multi-tasking on predicting LDA topic distribution. **Phase 2.** Training ensemble scoring model, we compare the rank of spectra prediction from GNN and MLP encoding on candidate ranking problem for query spectra in the training set to predict a score on weighing the two models. Note that ESP focus on solving the three subproblems of metabolite annotation: GNN and MLP models in phase 1 focus on (1) molecular encoding; attention and multi-tasking on LDA topic distribution prediction in phase 1 focus on (2) spectra encoding; ensemble scoring based on ranks of target molecule from two models in phase 2 focus on (3) candidate ranking.

## Results

### ESP overview

The ESP model improves on current MLP and GNN models by capturing spectral peak dependencies and by combining spectral predictions of the GNN and MLP-based models to achieve the highest candidate ranking. The ESP model is trained in two phases (Fig. 2). In phase 1, GNN and MLP-based models are trained to predict the spectra. In phase 2, the spectra prediction models are evaluated on candidate ranking, and the ranking results are used to train an ensemble classifier to judiciously weigh the MLP and GNN spectra predictions. Phase 1 thus addresses the first two subproblems and phase 2 addresses the third subproblem in Fig. 1.

- • **Phase 1. Molecular encoding and spectra prediction.** MLP- and GNN-based models are trained in end-to-end fashion to encode the molecules and predict the spectra. As input, the MLP model utilizes the ECFP molecular fingerprint while the GNN model utilizes the molecular graph. Both models predict the intensity of the spectra binned at 1Da intervals. To improve over prior MLP [(17)] and GNN [(14)] spectra prediction models, we test various GNN models [(18, 19, 20, 21)] and select the best performing model, Graph Isomorphism Network with Edge features (GINE)[(22)]. Bidirectional prediction, originally proposed for MLP models [(17)], is added to the GNN models to aid in predicting intensities of larger fragments. Spectra prediction accuracy is enhanced by incorporating peak dependencies using attention mechanism and spectral topic distributions (motifs). Multi-head attention [(11)] is applied to capture pairwise peak dependencies. Through multi-task learning, ESP predicts spectral motifs that are learned on our dataset through topic modeling [(15, 23)]. As in prior works [(16)], peaks are assumed words, and spectra are assumed documents. Each spectral topic is modeled as a probability distribution over a vocabulary of peaks (mass-to-charge (m/z) values and their intensities), while each spectra is modeled as a probability distribution over topics. The latter is referred to as a spectral motif. The MLP and GNN models combined with peak dependencies (PD) are referred to as MLP-PD and GNN-PD, respectively. Further, experimental instrument settings are used in MLP and GNN-based models, thus explicitly accounting for collision energies and instrument types, and allowing for spectra predicting and candidate ranking under a wide range of instrument settings.

- • **Phase 2. Ensemble model training based on candidate ranking.** We train an ensemble model that judiciously combines spectra predicted by the trained GNN-PD and MLP-PD models. Because we aim to solve the candidate ranking problem, the ensemble model is trained to leverage the ranking capabilities of the two models. As the ranking task requires candidate molecules/spectra, our training dataset is stratified by molecular formula, thus forming molecular candidate lists with known spectra. Each paired spectrum/molecule therefore utilizes spectra/molecules within its strata as candidates. As candidates from molecular databases typically do not have known spectra (if they did, we would have used them for training!), this stratification strategy allows us a rich molecular candidate dataset with known spectra. The MLP-PD and GNN-PD are used to rank the candidates. Ranking performance is reported using spectral similarity and the rank of the target molecule within the candidate set. Each training example is thus assigned a ranking under each model. Additionally each example is assigned a label to indicate which of the two models, GNN-PD or MLP-PD, outperforms the other in terms of ranking. Based on the ranking positions and their differences, a score is assigned to each example to indicate its importance in distinguishing between the ranking performance of the two models. The importance score is computed using symmetric mean absolute percentage error (SMAPE) and provides higher weights for lower ranks while favoring training examples with better rank performances. Using the importance weights, a classifier, referred to as the *ensemble classifier*, is then trained on the GNN/MLP labels. During test, the predicted label probabilities for a candidate spectra are used to weight the MLP-PD and GNN-PD predicted spectra.

The ESP model is trained on the NIST-20 LC-MS/MS spectra data under positive mode with precursor type [M+H]+, with different collision energy levels [(24)]. Spectra is binned into 1000 bins, each covering a 1 Da range of mass-to-charge (m/z) ratios. To avoid over representing the molecules with numerous spectra under different collision energy levels, a maximum of 5 representative spectra is randomly selected per molecule with replacement. We utilized 89,405 spectra, involving 17,881 molecules. To ensure molecules in the test set are not in the training and validation sets, we split the data on molecules. The data was split randomly for training, validation, and test sets at the ratio of 8:1:1. The test set had 12,375 spectra that correspond to 2,475 molecules.

During test, molecular candidates are retrieved from PubChem [(25)] for each test molecule, where candidates have the same molecular formula as the target molecule. To provide consistent comparisons of our results across different models, candidate sets are sampled to allow for a fixed average size of molecules per candidate set. The default average size is 100 molecules, unless noted otherwise. ESP is then applied to measured spectra in the test set and its corresponding candidate set. The ESP model first predicts the spectra under the MLP-PD and GNN-PD models. Then, it combines the spectra based on the probabilities predicted by ensemble classifier on the measured spectra. This last step determines the relative weighting of the MLP-PD and GNN-PD spectral predictions. The ESP model then recommends the molecular candidate whose predicted spectra has the highest spectral similarity to the measured spectra. We report our results by comparing against the baseline MLP [(17)] and GNN [(14)] models. On par comparisons with other tools [(26, 9, 27, 28)] provides limited insights into the performance of the underlying models due to the inaccessibility to models trained on our same exact training/test splits. Further, the data split during training/testing can be detrimental to performance. In prior work [(9)], it was demonstrated that splitting training and test sets based on spectra (instead of molecules) can lead to significantly higher performance due to the same molecule appearing in both training and test sets. Here, we demonstrate data split issues when training on well known molecules and testing on lesser known molecules. In addition, we show that ranking results are a strong function of the size and composition of the candidate sets.

### ESP outperforms MLP and GNN-based models

> Table 1: Metabolite annotation evaluation on [M+H] precursor mode and average 100-molecule candidate set size

| | Average rank | Rank@1 | Rank@3 | Rank@10 |
|---|---|---|---|---|
| | The lower the better | The higher the better | | |
| MLP | 7.768 | 0.530 | 0.716 | 0.859 |
| GNN | 6.629 | 0.588 | 0.778 | 0.894 |
| MLP-PD | 6.618 | 0.620 | 0.784 | 0.894 |
| GNN-PD | 5.981 | 0.624 | 0.799 | 0.906 |
| ESP-SL | 6.426 | 0.621 | 0.784 | 0.893 |
| ESP-RU | 4.903 | 0.631 | 0.818 | 0.916 |
| **ESP** | **4.621** | **0.666** | **0.824** | **0.921** |

To compare the performance of the ESP, MLP and GNN-based models, we report the average rank of the target molecule within the candidate set, and the average rank@k with $k={1,3,10}$ . The rank@k metric reflects the likelihood of identifying the target molecule among the *k*-top ranked candidates, and the rank@k results are averaged across the test set. On all metrics (Table 1), ESP outperforms the baseline GNN and MLP models, as well as the two models augmented the peak dependency analysis, MLP-PD, and GNN-DP. The average rank performance of 4.621 is a significant improvement over the baseline MLP and GNN models. Augmenting the MLP and GNN baseline models with peak dependencies improves the average rank for both models. However, MLP-PD improves by 15% over the MLP baseline, while GNN-PD improves by 8%. On average, ESP provides the correct chemical identification of a query spectra when examining the top 5 candidates in a 100-molecule average size candidate set. MLP and GNN-based models require a minimum of 6 candidates. ESP improves more on the average rank than on the rank@1, rank@3, and rank@10.

> Figure 3: Spectral loss difference (x-axis) versus rank difference (y-axis) between MLP-PD and GNN-PD results for test set molecules. Spectral prediction loss is computed using the negative cosine similarity between measured and predicted spectra. Candidate ranking performance is the rank of target molecule per each model. The rank and loss difference metrics are in agreement in some cases (blue points in two quadrants), but there are cases of disagreement (orange points). Importantly, the correlation of the two metrics is weak (R^2 score is 0.579).

Preliminary analysis of the GNN and MLP model performance on test sets spurred the idea of combining the two models. For our test set, GNN ranks the target molecule higher than MLP for 24% of the target molecules, while MLP ranks higher on 25% of target molecules. GNN and MLP tie for 51% of the cases. To further understand performance differences, we plot the correlation between rank differences of the MLP-PD and GNN-PD models and their respective spectral loss between measured and predicted spectra for the test set (Fig. 3). In most cases, the spectral prediction loss and ranking differences are in agreement for the two models (blue points in the upper right and lower left quadrants). It is tempting to conclude that spectral prediction loss is a good proxy for the desired ranking tasks. However, the correlation between the spectral loss and the ranking is weak ( $R^{2}$ score is 0.579). Therefore, the spectral prediction loss may not strongly predict candidate ranking. As the goal of annotation is to achieve the best possible ranking performance, combining the MLP and GNN spectral outputs based on the ranking results (and not on the spectral loss differences) is a natural next step, and allows benefiting from both GNN and MLP-based spectra prediction models.

### Training on MLP and GNN-based models ranking benefits ESP

ESP is trained on the rankings obtained from MLP-PD and GNN-PD. Further, each example is weighted by SAMPE. We first assess the benefits of using ranking instead of spectral loss. We develop a model, ESP-spectra_loss (ESP-SL), where the ensemble classifier is trained using importance weights in proportion to the spectral loss differences (not rank differences). Specifically, the ensemble classifier is trained on the GNN/MLP labels now generated based on the smaller of the two predicted spectra losses. ESP-SL achieves a 6.426 average rank, thus performing somewhere between the MLP-PD and GNN-PD models.

Next, to evaluate the benefit of weighting each sample via SMAPE instead of uniform weighting, we develop a model ESP-rank_uniform (ESP-RU), where the ensemble classifier is trained on the GNN/MLP labels generated based on rank results, but each training example is weighted uniformly. ESP-RU underperforms ESP, where the former incurs a 6% drop in average rank. However, the drops in rank@k are not as significant as the average rank. The discrepancy of the changes in average rank vs rank@k indicates the presence of ”difficult” to rank molecules. The average rank vs rank@k performance differences are consistent for all models (Table 1, and Supplementary Fig. S2).

### Candidate quantity and quality dictate ranking performance

> Figure 4: Candidate ranking performances (rank@k) for various settings. Results are reported for a candidate set of 100, unless otherwise noted. A) Different number of candidates (cand) (50, 100, 250, 1000). B) Least and most similar 100 candidates. C) Random data split versus realistic split assuming 100 candidates. D) ESP performance on full positive dataset vs ESP performance on precursor [M+H]+ only.

We utilized a fixed average candidate set size of 100 molecules to facilitate our model evaluation efforts. However, the presence of difficult-to-rank molecules even within a fixed average candidate set size led us to analyze and explore candidate molecular sets retrieved from PubChem. Candidate set sizes varied tremendously, where some chemical formula retrieval yielded over 10,000 molecular candidates (Supplementary Fig. S3A). Further, pairwise (MACCS) fingerprint similarity analysis between each test molecule and its candidates revealed a wide range of similarities (Supplementary Fig. S3B). Our hypothesis is that larger candidate sets and those with many similar candidates to the test molecule are more challenging than their counterparts. We explore this hypothesis by varying the size and diversity of the candidate sets for molecules in our test sets.

The ESP model was used to predict and rank spectra for the same test target molecules but with different number of candidates molecules (Fig. 4A). The candidate sets with differing sizes were generated by randomly sampling from the candidates retrieved from PubChem. We vary the candidates size to 50, 100, 250 and 1000 molecules and report on rank@k, for $k=1$ to $k=20$ . Clearly, smaller candidate sizes yield better candidate ranking, concluding that the size of the candidate set has a significant impact on candidate ranking performance. The same trend holds for the MLP-PD and GNN-PD models (Supplementary Fig. S4 A, B and C).

To assess the difficulty in ranking due to the similarity of the candidate molecules to the target molecule, two 100-molecule candidate sets generated for each target test molecule: those that are most and least similar to the test molecules. Molecular similarity is calculated using pairwise MACCS fingerprint between candidate and target molecules. ESP performs best on the least similar candidates (Fig. 4B) and shows higher rank performance until rank 5, after which the model has comparable rank@k performance with randomly selected candidate sets. As expected, the model is more challenged with sets of candidates most similar to the target molecule than when using a randomly selected set of candidates. The rank@k performance decreases for all shown ranks. Importantly, a high similarity yet smaller candidate set (100 molecules) results in poorer performance when compared to a large (1000 molecules) randomly selected candidate set, up to the rank of 18. The performance of MLP-PD and GNN-PD follow a similar trend to ESP (Supplementary Fig. S5 A and B). Further, MLP-PD outperforms ESP for rank 1-3 on the most similar dataset, highlighting the value of domain expertise in the fixed fingerprints and gaps in GNN representation learning.

### Realistic data split

Another source of difficulty in ranking candidates is the lack of similar molecules or spectra in the training dataset. While some molecules are popular in databases due to their known biological or chemical significance, such as their role in primary metabolism or their environmental relevance, there is limited documentation for many metabolic products. We evaluate how the model performs under such a ”realistic split” scenario [(29)], where the model is trained on well annotated molecules but tested on less popular molecules. Molecules are clustered based on MACCS molecular fingerprint similarity. UPGMA (the unweighted pair group method with arithmetic mean) [(30)] clustering method is applied on the first two dimension of t-SNE for the molecular fingerprint space (Supplementary Fig. S6A). This clustering method results in 50 generated spectra. The larger 29 clusters where used for training, while the smaller 21 clusters were used for testing. This specific split was selected to ensure models trained on realistic split are exposed to similar amount of training data as used in random split. ESP ranking under the realistic split drops when compared to the performance on a random split (Fig. 4 C), but the gap under the two splits narrows at higher ranks. This drop in performance is consistent for the the MLP-PD and GNN-PD models (Supplementary Fig. S6B). The performance of the GNN-PD is a close match to that of ESP, highlighting again the importance of learned representations.

### Full positive mode model performance

Provided with the appropriate data, the ESP model can be trained to predict spectra under various instrument settings, including precursor types and collision energies. To evaluate ESP’s performance on multiple instrument setting, we train and replicate the experiments on all positive mode spectra from the NIST20 dataset with various precursor types such as [M+H]+, [M+H-H2O]+, [M+H-2H2O]+, [M+H-NH3]+, and [M+Na]+. The relative performance of the ESP models on all positive mode spectra is consistent with the performance of ESP on only [M+H]+ precursor types with some degradation (Fig. 4D). The performance trend is similar for the GNN-PD and MLP-PD models trained under multiple instrument settings (Supplementary Fig. S6C and Supplementary Table S1).

## Methods

### MLP- and GNN-based Molecular encoding

The MLP-based models encode the ECFP molecular fingerprint, while the GNN-based models encode a molecular graph. The models therefore learn a latent molecular representation vector, $\mathbf{z}$ :

$\displaystyle\mathbf{z}=\mathbf{z}_{\mathrm{MLP}}\quad\mathrm{OR}\quad\mathbf{z}_{\mathrm{GNN}}$ (1)

where $\mathbf{z}_{\mathrm{MLP}}$ and $\mathbf{z}_{\mathrm{GNN}}$ will be later defined in (2) and (4), respectively.

We first describe the ${\mathrm{MLP}}$ model. In addition to the fingerprint, the MLP model encodes instrument settings, which specifies a one-hot encoding vector of the precursor type, if targeting more than one precursor type, and a value corresponding to the normalized collision energy. The fingerprint and the instrument settings are encoded by a single-layer fully connected neural network, $\mathrm{NN(\cdot)}$ , to predict the vector $\mathbf{z}_{\mathrm{MLP}}$ :

$\displaystyle\mathbf{z}_{{\mathrm{MLP}}}$ $\displaystyle={\mathrm{MLP}}(\mathbf{X})$ (2)

with $\mathbf{X}$ includes both fingerprint $\mathbf{X}_{{\mathrm{FP}}}$ and instrument setting $\mathbf{X}_{{\mathrm{IS}}}$ as features,

$\displaystyle{\mathrm{MLP}}(\mathbf{X})={\mathrm{NN}}\left({\mathrm{CONCAT}}\left({{\mathrm{NN}}(\mathbf{X}_{{\mathrm{FP}}}}),~{\mathrm{NN}}(\mathbf{X}_{{\mathrm{IS}}})\right)\right)$ (3)

The GNN model encodes a molecular graph, $G=(V,E)$ , where graph nodes $v\in V$ correspond to atoms, and graph edges $(u,v)\in E$ correspond to bonds. We augment node features with the instrument settings. The GNN latent representation vector $\mathbf{z}_{{\mathrm{GNN}}}$ is defined as:

$\displaystyle\mathbf{z}_{\mathrm{GNN}}={\mathrm{GNN}}(G)$ (4)

We use Graph Isomorphism Network with Edge features (GINE) [(22)] to encode $G$ . Besides GINE, we explored a number of GNNs, including Graph Isomorphism Network (GIN) [(18)], Graph Attention Networks (GAT) [(19)], Relational Graph Convolutional Networks (R-GCN) [(20)], and the Weisfeiler-Lehman network (WLN) [21], which was utilized in our prior work [(14)]. Our experiments showed that GINE outperformed other models, potentially due to GIN’s provably maximum discriminative power among GNNs [(18)].

We describe the GINE model with $K$ layers. Node features contain atom information, including atom type and atom mass $\mathbf{X}_{\mathrm{ATOM}}$ , and instrument setting $\mathbf{X}_{\mathrm{IS}}$ ; they are encoded by a single-layer fully connected neural network. The node representations are initialized as $\mathbf{h}_{v}^{0}$ :

$\displaystyle\mathbf{h}_{v}^{0}={\mathrm{NN}}\left({\mathrm{CONCAT}}\left({{\mathrm{NN}}(\mathbf{X}_{\mathrm{ATOM}}}),~{\mathrm{NN}}(\mathbf{X}_{{\mathrm{IS}}})\right)\right)$ (5)

Edge features represent bond types. Edge representation at the $k$ -th layer $\mathbf{h}_{e}^{k}$ is computed from the encoded bond type $\mathbf{X}_{e}$ as $\mathbf{h}_{e}^{k}={\mathrm{NN}}(\mathbf{X}_{e})$ . Assuming $\mathbf{h}_{v}^{k}$ is the representation of node $v$ , (4) is defined as:

$\displaystyle\mathbf{m}_{v}^{k}=\sum_{u:\left(u,v\right)\in E}\mathbf{h}_{u}^{k-1}+\sum_{e=(u,v)\in E}\mathbf{h}_{e}^{k-1}$ $\displaystyle\mathbf{h}_{v}^{k}=\mathrm{ReLU}\left({\mathrm{NN}}^{k}(\mathbf{m}_{v}^{k})\right)$ $\displaystyle\mathbf{z}_{\mathrm{GNN}}=\mathrm{READOUT}(\mathbf{h}_{v}^{K})$ (6)

where $\mathbf{m}_{v}^{k}$ is the message for node $v\in V$ , updated from its neighboring nodes ( $u:\left(u,v\right)\in E$ ) and connected edges ( $e=(u,v)\in E$ ). The $\mathbf{z}_{\mathrm{GNN}}$ is the molecular representation obtained from a $\mathrm{READOUT}$ function using the last layer’s embedding $\mathbf{h}_{v}^{K}$ . We follow GINE and instantiate $\mathrm{READOUT}$ as mean pooling.

### Spectra prediction

Given a molecular encoding $\mathbf{z}$ , we predict the values of peak intensity at binned m/z ratios. As we discretize our data, we assume $P$ discreet bins, where each bin spans a 1-Da range of m/z values between 0 and 1000 Da. The predicted spectrum, $\mathbf{\hat{y}}$ , and mass spectra prediction loss, $\mathcal{L}$ , are defined as:

$\displaystyle\mathbf{\hat{y}}=\mathrm{PRED}(\mathbf{z})$ $\displaystyle\mathcal{L}=-cos(\mathbf{\hat{y}},\mathbf{y})$ (9)

where $\mathrm{PRED}(\cdot)$ is neural network that predicts spectra from molecular representation $\mathbf{z}$ , and $cos(\cdot,\cdot)$ is the cosine similarity between the predicted spectra, $\mathbf{\hat{y}}$ , and the query spectra, $\mathbf{y}$ . For all $\mathrm{PRED}(\cdot)$ functions, we applied a two-layer MLP augmented with bidirectional prediction mode [(17)], which increases the prediction accuracy on the larger fragments that arise due to neutral losses.

#### Modeling peak dependencies using attention

Spectral peaks may co-occur in groups reflecting a particular combination of fragments. Encoding such dependencies among co-occurring peaks is beneficial. With this observation, we enhance MLP and GNN models to *learn* dependencies among peaks using two techniques, attention mechanism and multi-task learning of predicting LDA topic distributions.

To capture dependencies among peaks, we use a multi-head co-occurrence matrix $Q$ of $L$ heads to capture peak-to-peak co-occurrence. The spectral prediction after the attention layer, $\mathbf{\hat{y}}_{co}$ , is therefore defined as:

$\displaystyle\mathbf{\hat{y}}_{co}=\sum_{l}^{L}\mathbf{\hat{y}}\mathbf{Q}_{l}\mathbf{\tau}_{l},\quad l\in\{1,...,L\}$ (11)

where $\mathbf{Q}_{l}$ is the $l$ -th head co-occurrence matrix, sized at ${P\times P}$ , where $P$ is the length of a spectrum vector. $\mathbf{\tau}_{l}$ is a likelihood assignments for $l^{th}$ layer, and $\sum_{l}^{L}\mathbf{\tau}_{l}=1$ . Both $\mathbf{Q}_{l}$ and $\mathbf{\tau}_{l}$ are learned during training.

As calculating a co-occurrence matrix for all pairwise peaks ( $P\times P$ dimension) is computationally expensive, we instead approximate the co-occurrence matrix by calculating a lower dimension matrix $\mathbf{D}_{l}$ . $\mathbf{D}_{l}$ has dimensions of $P\times M$ , where $M$ is the lower dimension and $M<P$ (Supplementary Fig. S7):

$\displaystyle\mathbf{Q}_{l}=\mathbf{D}_{l}\mathbf{D}_{l}^{\top}$ (12)

We combine the spectra prediction (after the attention layer) with the original prediction (prior to the attention layer) as follows:

$\displaystyle\mathbf{\hat{y}_{update}}=\theta\mathbf{\hat{y}}+(1-\theta)\mathbf{\hat{y}}_{co}$ (13)

where $\mathbf{\hat{y}_{update}}$ is the updated spectra and $\theta$ is a hyperparameter. For the rest of the manuscript, we drop the ”updated” notation, and use $\mathbf{\hat{y}}$ for the updated predicted spectra.

#### Predicting LDA topic distributions as a secondary task

To further exploit peak dependencies, we run Latent Dirichlet allocation (LDA) in sklearn to learn spectral motifs. LDA assigns each spectra one or more spectral topics. We use a spectra matrix $\mathbf{Y}=[\mathbf{y}_{1}^{\top},\mathbf{y}_{2}^{\top},\ldots,\mathbf{y}_{N}^{\top}]$ , where $N$ is the number of training data points). The LDA model is learned based on $\mathbf{Y}$ and it assigns likelihood of topic distributions per spectra as follows:

$\displaystyle\mathbf{R}=\mathrm{LDA}(\mathbf{Y})$ (14)

where $\mathrm{LDA}(\cdot)$ is the learned LDA model, and $\mathbf{R}$ represents the vertical stacking of topic distributions for each spectra, $\mathbf{r}$ .

We then predict the distribution of LDA topics for each spectra as an auxiliary task using Multi-task Learning (MTL). We assume the predicted topic distribution from the LDA model as ground truth labels. Learning this distribution improves molecular representation and therefore results in enhanced spectral prediction. Assuming T LDA topics, and topic distribution $\mathbf{r}$ , we define the prediction function and loss for the auxiliary task as follow:

$\displaystyle\mathbf{\hat{r}}=\mathrm{AUX}(\mathbf{z})$ $\displaystyle\mathcal{L}_{\mathrm{AUX}}=-\sum_{t}^{T}\mathbf{r}_{t}\log(\mathbf{\hat{r}}_{t})$ (15)

where $\mathbf{r_{t}}$ is an entry for topic $t$ in $\mathbf{r}$ , $\mathbf{\hat{r}}_{t}$ is an entry for topic $t$ in the predicted spectral topic distribution $\mathbf{\hat{r}}$ , and the auxiliary function $\mathrm{AUX}(\cdot)$ is implemented using two fully connected layers.

### Candidate ranking based on spectra predictions

Spectral prediction is performed using both the MLP-PD and the GNN-PD models on molecules within a candidate set $C$ . Given a molecule $t$ , and its spectra, $\mathbf{y}_{t}$ , the spectral prediction loss for $t$ and the candidates in $C$ is computed by comparing the spectral prediction against $\mathbf{y}_{t}$ using cosine similarity:

$\displaystyle\mathcal{L}_{t}=-cos(\mathbf{\hat{y}_{t}},\mathbf{y}_{t})$ $\displaystyle\mathcal{L}_{c}=-cos(\mathbf{\hat{y}_{t}},\mathbf{y}_{c}),\quad c\in C$ (17)

Based on the sorted losses, we compute the MLP and GNN-based rankings, $Rank^{\mathrm{MLP}}_{t}$ and $Rank^{\mathrm{GNN}}_{t}$ , respectively, corresponding to the rank of $t$ among the candidates.

### Rank-based ensemble model

To use the MLP- and GNN-based spectra predictions to maximize candidate ranking, we train an ensemble model to learn a weighted sum of the MLP-PD and GNN-PD spectral predictions. As our goal is to perform candidate ranking, the model learns the weighted sum of the two predictions based on ranking results. Several steps are required for training the ensemble scoring model.

First, we group spectra in the training set based on their associated molecular formulae. Each such group provides a molecular candidate set (same molecular formulae, but different molecular arrangements) without the need for retrieving candidates or spectra beyond those available in the training set. Each spectra is treated as query spectra with a known target molecule. All other molecules in the group are considered the candidate set.

Second, for each training spectra, its known target molecule, and its candidate set, $Rank^{\mathrm{MLP}}$ and $Rank^{\mathrm{GNN}}$ are computed. Based on the ranking of the two models, we define labels for the classifier, $\mathbf{d}^{\mathrm{MLP}}$ and $\mathbf{d}^{\mathrm{GNN}}$ , for each query spectra as follows:

$\displaystyle\mathbf{d}^{MLP}=\begin{cases}1,&Rank^{\mathrm{MLP}}\leq Rank^{\mathrm{GNN}}\\ 0,&\text{otherwise}\end{cases}$ $\displaystyle\mathbf{d}^{\mathrm{GNN}}=1-\mathbf{d}^{\mathrm{MLP}}$ (19)

A $\mathbf{d}^{\mathrm{MLP}}$ true value indicates that the query spectra is best ranked by the MLP-based model. As the training of the ensemble model might benefit differently from each training example, we compute a weighting, $\gamma_{i}$ , for each sample point in our training data. A sample is more important if the ranking of one of the models is better than the other model, indicating that the winning model has better discriminative power towards the sample. The difference in ranks between the two models also indicates better discriminative abilities. $\gamma$ is therefore computed based on the symmetric mean absolute percentage error (SMAPE) metric as follows:

$\displaystyle\gamma=\frac{|Rank^{\mathrm{GNN}}-Rank^{\mathrm{MLP}}|}{Rank^{\mathrm{GNN}}+Rank^{\mathrm{MLP}}}$ (21)

Once we obtain the weighting for each training sample, we can then train an ensemble scoring model to predict the MLP and GNN labels, $\mathbf{\hat{d}}^{\mathrm{MLP}}$ and $\mathbf{\hat{d}}^{\mathrm{GNN}}$ , under loss $\mathcal{L}_{\mathrm{ENS}}$ :

$\displaystyle\mathbf{\hat{d}}^{\mathrm{MLP}}=f_{\mathrm{ENS}}(\mathbf{y})$ $\displaystyle\mathbf{\hat{d}}^{\mathrm{GNN}}=1-\mathbf{\hat{d}}^{\mathrm{MLP}}$ $\displaystyle\mathcal{L}_{\mathrm{ENS}}=\sum_{i}^{N}\gamma_{i}\cdot\mathrm{BCE}(\mathbf{\hat{d}}^{\mathrm{MLP}}_{i},\mathbf{d}^{\mathrm{MLP}}_{i})$ (22)

where $f_{\mathrm{ENS}}$ is a function that approximates the MLP label, and $\mathbf{y}$ is the spectra in training set. $\mathrm{BCE}$ is the Binary Cross Entropy (BCE) function that compares each of the predicted probabilities to its class label, and $N$ is the number of training spectra.

When using the ensemble model during the test phase, the MLP-PD and GNN-PD models predict the spectra for the candidate set. Further, $\mathbf{\hat{d}}^{\mathrm{MLP}}$ and $\mathbf{\hat{d}}^{\mathrm{GNN}}$ are computed as above on the query spectra $\mathbf{y}$ . The predicted spectra is therefore computed as:

$\displaystyle\mathbf{\hat{y}}=\mathbf{\hat{d}}^{\mathrm{MLP}}\mathbf{\hat{y}}_{\mathrm{MLP}}+\mathbf{\hat{d}}^{\mathrm{GNN}}\mathbf{\hat{y}}_{\mathrm{GNN}}$ (25)

Candidate ranking then proceeds to identify the best ranking for the query spectra by calculating the similarity on spectra predictions (discussed in **Candidate ranking based spectra predictions**).

## Discussion

This work proposed a novel molecule-to-spectra prediction model, ESP, for metabolite annotation. The model learns a weighting on the outputs of MLP and GNN predictors to generate a spectral prediction for a candidate molecule. The average rank performance of the MLP and GNN models are enhanced by peak dependency considerations, including the addition of multi-head attention mechanism on peaks within the spectra and multi-tasking on spectral topics. The ensemble model significantly improves average candidate ranking performance over MLP and GNN baseline models.

ESP innovates over prior molecule-to-spectrum prediction approaches and provides several insights. First, because our experiments highlight the merits of using both learned and fixed representations, ESP is designed to exploit both MLP and GNN models. Fixed representations proved powerful when ranking on the most similar candidate sets, while learned representations outperformed fixed representations in all other cases. Second, ESP improves on spectral prediction by capturing peak co-dependencies. ESP demonstrated two successful yet complementary strategies: multi-head attention mechanism on the peaks, and learning spectra motifs as secondary task via multi-task learning. Third, our analysis provided the insight that spectral loss weakly correlates with rank and we showed that spectral loss is less competitive when compared to ranking loss. Deep learning models thus will benefit from rank-learning tasks instead of relying on spectral loss, a common practice. Fourth, while we performed model selection during training on the basis of average rank, we could alternatively select the model with the best top rank, or rank@k for a specified *k*. Focusing on average rank allowed us to research the presence and rationale for ”difficult-to-rank” molecules. Finally, ESP stratifies the training data by molecular formulas to create candidate sets. This strategy proved successful in training ESP on a ranking task. The broader idea, however, is that stratifying training data can maximize the challenging task of within-strata discriminative learning.

ESP utilizes additional information in the form of spectral topics to learn peak dependencies. Prior works have augmented candidates with additional information to enhance ranking predictions. MetFrag utilizes additional information such as citations to prioritize the candidates [(12)]. CSI:FingerID utilizes fragmentation trees that best explain the spectra [(31, 32)] to improve mapping candidates to their corresponding fingerprints [(33, 9)]. In addition to learning to rank, we expect auxiliary information in various forms, such as biochemical [(34)] data or data augmentation [(10)] to improve annotation.

Another important aspect of this work is demonstrating the strong dependence of the results on the candidate set size, and more importantly, on the candidate similarity to the target molecule. Thus devising strategies to engineer an appropriate candidate set [(35)] or to constraint de novo molecular generation becomes an important aspect of improving annotation. We further demonstrated that annotation results are a function of the training/test data splits, and one must consider the candidate set size and candidate similarity to the target molecule. These dependencies were consistent for ESP, and the MLP and GNN-based models. As prior works have not demonstrated otherwise, we suspect that other annotation tools are also sensitive to data split and candidate selection. The lack of standardized benchmark sets and transparency in selecting test and candidate molecules prevents meaningful performance comparisons regrading the underlying computational approaches. We suspect that the emergence of recent deep-learning annotation models will unify our community efforts in benchmark developments. Another important aspect of this work is showing that neural networks can be adapted to learn spectral prediction under different collision energies and adducts. However, as demonstrated, there is a drop in performance when training/evaluating for a wide range of instrument settings. Deep learning techniques such as domain generalization and zero-shot learning stand to further enhance this aspect of metabolite annotation.

This research is supported byXXXX
