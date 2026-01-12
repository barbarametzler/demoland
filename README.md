# DemoLand — Predicting air pollution and house prices with satellite embeddings and structured data

This repository contains the end-to-end code used in the manuscript:

**“Is a (satellite) image worth a thousand data points? Comparing machine learning approaches to predict environmental and social inequalities in England”**

It implements data preparation, feature construction, model training, evaluation, and figure/table reproduction for:
- **Air pollution** (a weighted composite of PM2.5, PM10, NO₂, O₃, SO₂ from DEFRA UK AIR; 1 km grid)
- **House prices** (price-per-sqm at Output Area level from Chi et al. 2018–2019)

Satellite-image embeddings are generated using a separate repository:
- **sat_embeddings**: `https://github.com/barbarametzler/sat_embeddings`

---

## Data sources

### Satellite imagery (embeddings input)
- Corbane et al. (2020) global cloud-free Sentinel-2 composite (2017–2018).  
  See manuscript for details and citation.

Embeddings are computed with:
- `https://github.com/barbarametzler/sat_embeddings`

### Air pollution
- DEFRA UK AIR gridded concentrations (PM2.5, PM10, NO₂, O₃, SO₂), 1 km resolution.  
  Licence/access: `https://uk-air.defra.gov.uk/data/gis-licences`

We combine pollutants into a single weighted air-pollution measure following standard European Environmental Agency practice (see manuscript Methods for exact weights and formula).

### House prices
- Chi et al. dataset (2018–2019): price-per-square-metre derived from Land Registry Price Paid Data + Domestic EPCs (OA level).  
  See manuscript for details and citation.

**Note:** Model outputs are reported as **percentage change from the OA mean baseline price per sqm**, rather than absolute prices (see manuscript for rationale).
