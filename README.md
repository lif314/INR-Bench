
<p align="center">
  <h1 align="center"><sup></sup>INR-Bench: A Unified Benchmark for Implicit Neural Representations in Multi-Domain Regression and Reconstruction</h1>

  <h3 align="center"><a href="https://github.com/lif314/UINRs-Solver">🌐Project page (comming soon)</a> | <a href="https://arxiv.org/abs/2510.10188">📝Arxiv</a></h3>
  <div align="center"></div>
</p>

<details open=""><summary><b>Abstract</b>
</summary>
Implicit Neural Representations (INRs) have gained success in various signal processing tasks due to their advantages of continuity and infinite resolution. However, the factors influencing their effectiveness and limitations remain underexplored. To better understand these factors, we leverage insights from Neural Tangent Kernel (NTK) theory to analyze how model architectures (classic MLP and emerging KAN), positional encoding, and nonlinear primitives affect the response to signals of varying frequencies. Building on this analysis, we introduce INR-Bench, the first comprehensive benchmark specifically designed for multimodal INR tasks. It includes 56 variants of Coordinate-MLP models (featuring 4 types of positional encoding and 14 activation functions) and 22 Coordinate-KAN models with distinct basis functions, evaluated across 9 implicit multimodal tasks. These tasks cover both forward and inverse problems, offering a robust platform to highlight the strengths and limitations of different neural models, thereby establishing a solid foundation for future research. 
</details>

## How to run
See `benchmark_xx`, some test datasets are in the `data` folder.

<!-- TABLE OF CONTENTS -->
<details open="open" style='padding: 10px; border-radius:5px 15px 15px 5px; border-style: solid; border-width: 1px;'>
  <summary><strong>Table of Contents</strong></summary>
  <ol>
    <li>
      <a href="#Overview">Framework Overview</a>
    </li>
    <li>
      <a href="#Tasks">Tasks</a>
    </li>
    <li>
      <a href="#Experiments">Experiments</a>
      <ol>
        <li><a href="#2D-Image-Fitting">2D Image Fitting</a></li>
        <li><a href="#2D-Image-Inpainting">2D Image Inpainting</a></li>
        <li><a href="#Audio-Signal-Representation">Audio Signal Representation</a></li>
        <li><a href="#Neural-Radiance-Field">Neural Radiance Field</a></li>
        <li><a href="#Image-Denoising">Image Denoising</a></li>
        <li><a href="#Possion-Image-Reconstruction">Possion Image Reconstruction</a></li>
        <li><a href="#Signed-Distance-Functions">Signed Distance Functions</a></li>
        <li><a href="#Image-Super-Resolution">Image Super Resolution</a></li>
        <li><a href="#CT-Reconstruction">CT Reconstruction</a></li>
        <li><a href="#Occupancy-Networks">Occupancy Networks</a></li>
        <li><a href="#Wave-Equation">Wave Equation</a></li>
        <li><a href="#Full-wave-Inversion">Full-wave Inversion</a></li>
      </ol>
    </li>
    <li>
      <a href="#Acknowledgement">Acknowledgement</a>
    </li>
    <li>
      <a href="#Citation">Citation</a>
    </li>
  </ol>
</details>

# Overview
![overview](./assets/overview.png)

# Tasks
![task](./assets/task.png)

# Experiments
## 2D Image Fitting
![rgb](./assets/rgb.png)

## 2D Image Inpainting
![inpainting](./assets/inpainting.png)

## Audio Signal Representation
![audio](./assets/audio.png)

## Neural Radiance Field
![nerf](./assets/nerf.png)

## Image Denoising
![denoising](./assets/denoising.png)

## Possion Image Reconstruction
![possion](./assets/possion.png)

## Signed Distance Functions
![sdf](./assets/sdf.png)


## Image Super Resolution

## CT Reconstruction

## Occupancy Networks

## Wave Equation

## Full-wave Inversion

# Acknowledgement

# Citation


