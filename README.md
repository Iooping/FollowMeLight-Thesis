# Follow-Me Light (FmL) — Dynamic Pedestrian Lane Illumination

**Capstone thesis:** *Pedestrian Lane with Dynamic Line-by-Line Illumination for Night-Time Safety*
Carlos Hilado Memorial State University (CHMSU), BS Computer Engineering — defended May 2026.
Author: **Joshua Cordova** ([portfolio](https://cordova-portfolio.vercel.app) · [LinkedIn](https://www.linkedin.com/in/joshua-cordova-445442247))

## The problem

Pedestrian lanes are poorly visible at night, especially where street lighting is weak or absent. Drivers notice crossings late; pedestrians cross unlit road segments. Fixed, always-on lane lighting wastes energy and still doesn't tell a driver *where* in the lane a person actually is.

## The system

Follow-Me Light watches the crossing with a camera and lights up **only the lane segment where a pedestrian is walking**, line by line, following them across the road:

1. A **Raspberry Pi 4** with a **NoIR (infrared-sensitive) camera** observes the pedestrian lane at night.
2. A custom-trained **YOLO11n** object-detection model locates pedestrians in each frame.
3. The pedestrian's position is mapped to the lane's illumination segments.
4. The corresponding segment lights up, creating a moving band of light that tracks the pedestrian — visible to drivers, and only on when someone is crossing.

## Hardware

- Raspberry Pi 4 (edge inference + control)
- Raspberry Pi NoIR camera (night vision)
- Segmented lane illumination driven from the Pi
- Custom interface/shield hardware designed for the prototype

## Model training

The YOLO11n model was fine-tuned for pedestrian detection across three training runs (V1.0–V1.2). Full per-epoch training logs are in [`results/`](results/), and the analysis scripts used to plot and compare runs are in [`analysis/`](analysis/).

| Run | Epochs | Best mAP@0.5 | Precision | Recall | mAP@0.5:0.95 |
|-----|--------|--------------|-----------|--------|--------------|
| V1.0 | 128 | 0.983 (epoch 120) | 0.955 | 0.946 | 0.678 |
| V1.1 | 45 | 0.978 (epoch 44) | 0.946 | 0.947 | 0.677 |
| V1.2 | 100 | 0.982 (epoch 99) | 0.951 | 0.954 | 0.687 |

The final V1.2 model reaches **mAP@0.5 ≈ 0.982** with precision 0.951 and recall 0.954 on validation — accurate enough for reliable real-time triggering of the lane segments on the Pi.

## Repository structure

```
├── analysis/
│   ├── compare_maps.py    # Compare mAP curves across training runs
│   └── plot_results.py    # Ultralytics-style metric plots from results CSVs
└── results/
    ├── resultsV1.0.csv    # Training run V1.0 (128 epochs)
    ├── resultsV1.1.csv    # Training run V1.1 (45 epochs)
    └── resultsV1.2.csv    # Training run V1.2 (100 epochs, final model)
```

The full thesis paper, user manual, and demo videos are kept by the author and available on request.

## Links

- Portfolio project page: https://cordova-portfolio.vercel.app/projects
- Author: https://cordova-portfolio.vercel.app · https://www.linkedin.com/in/joshua-cordova-445442247
