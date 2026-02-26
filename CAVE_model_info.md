# CAVE (Conditional Variational Autoencoder) Model Implementation

The CAVE (Conditional Variational Autoencoder) implementation in this repository is identified as `trVAE` (Transfer Variational Autoencoder).

## File Path
`scarches/models/trvae/trvae.py`

## Model Class Name
`trVAE`

## Input Keys and Expected Shapes
The `forward` method of the `trVAE` class expects the following inputs:

- **x**: Input expression data (counts or normalized).
  - Shape: `(batch_size, input_dim)`
- **batch**: Condition labels (indices).
  - Shape: `(batch_size, )`
- **sizefactor**: Library size factors.
  - Shape: `(batch_size, )`
- **labeled**: (Optional) Labeled data indicator (unused in `forward`).
  - Shape: `(batch_size, )` or `(batch_size, 1)`

## Example Usage

### High-level Usage (via `TRVAE` wrapper)
The `TRVAE` class in `scarches/models/trvae/trvae_model.py` provides a high-level interface for training and using the model with `AnnData` objects.

```python
import scarches as sca
import scanpy as sc

# diverse_adata is an AnnData object
condition_key = 'study'
source_conditions = diverse_adata.obs[condition_key].unique().tolist()

# Initialize the model
trvae = sca.models.TRVAE(
    adata=diverse_adata,
    condition_key=condition_key,
    conditions=source_conditions,
    hidden_layer_sizes=[128, 128],
)

# Train the model
trvae.train(
    n_epochs=500,
    alpha_epoch_anneal=200
)

# Get latent representation
latent_matrix = trvae.get_latent()
latent_adata = sc.AnnData(latent_matrix)
```

### Low-level Usage (Direct `trVAE` instantiation)
If you need to use the `trVAE` model directly (e.g., within a custom training loop), you can instantiate it as follows:

```python
from scarches.models.trvae.trvae import trVAE
import torch

input_dim = 1000
conditions = ['cond1', 'cond2']
latent_dim = 10

# Initialize the model
model = trVAE(
    input_dim=input_dim,
    conditions=conditions,
    latent_dim=latent_dim,
    recon_loss='nb'
)

# Forward pass
batch_size = 32
x = torch.randn(batch_size, input_dim) # Random input
batch = torch.randint(0, len(conditions), (batch_size,)) # Random condition indices
sizefactor = torch.randn(batch_size) # Random size factors

recon_loss, kl_div, mmd_loss = model(x=x, batch=batch, sizefactor=sizefactor)
```
