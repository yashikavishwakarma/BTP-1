
# Satellite Frame Interpolation

This project focuses on enhancing the temporal resolution of satellite imagery using AI-based frame interpolation techniques. It aims to generate synthetic intermediate frames between consecutive satellite observations.

## Team Members
- Yashika
- Amaan
- Afzal

## Project Structure

```text
BTP-1/
│
├── Dashboard/
│
└── Satellite_Processing/
    │
    ├── INSAT/
    │   └── INSAT_Processing.ipynb
    │
    └── GOES/
        └── GOES_Processing.ipynb
```

## Components

- **Dashboard:** Interactive visualisation and comparison of interpolated satellite frames.
- **INSAT Processing:** Preprocessing and analysis of INSAT-3DS satellite imagery.
- **GOES Processing:** Preprocessing and analysis of GOES-19 satellite imagery.

## Interpolation Methods
- Linear Interpolation
- Super SloMo
- RIFE (Real-Time Intermediate Flow Estimation)

## Evaluation Metrics
- MSE (Mean Squared Error)
- MAE (Mean Absolute Error)
- RMSE (Root Mean Squared Error)
- PSNR (Peak Signal-to-Noise Ratio)
- SSIM (Structural Similarity Index)

## Future Work
- Develop a custom multi-scale RIFE architecture with time-gap conditioning.
- Fine-tune the model using satellite-specific datasets and explore multi-channel data fusion.
- Improve cloud structure preservation and temporal consistency using custom loss functions.
