
<p align="center">
  <h1 align="center"><sup></sup>Benchmarking  Coordinate-MLPs and Coordinate-KANs for Implicit Neural Representations: A Neural Tangent Kernel Perspective</h1>

  <h3 align="center"><a href="https://github.com/lif314/UINRs-Solver">🌐Project page (comming soon)</a> | <a href="https://github.com/lif314/UINRs-Solver">📝Paper (comming soon)</a></h3>
  <div align="center"></div>
</p>

<details open=""><summary><b>Abstract</b>
</summary>
As a fundamental component of implicit neural representations, coordinate-based MLPs have been extensively utilized in the domains of neural vision, language, and physics. However, the combination of simple linear transformations with nonlinear activations in MLPs renders them ineffective in capturing high-frequency signals and inefficient in parameter utilization. Numerous studies have attempted to address this issue through positional embedding or exploring activation functions with higher-order gradients. Nevertheless, these approaches often suffer from information loss or task-specific limitations. To overcome these challenges, this paper introduces the concept of Coordinate-based KANs, which decodes continuous elements in the target domain from discrete low-dimensional coordinate inputs, establishing a unified implicit neural representation based on the recently proposed Kolmogorov–Arnold networks. Additionally, we propose a model solver and an optimal basis function selection strategy based on this representation for various tasks, including 2D image fitting/inpainting/denoising, audio signal regression, novel view synthesis, 3D shape reconstruction, etc. Extensive experimental results demonstrate that our Coordinate-based KANs exhibit significant potential in these tasks, achieving comparable or superior performance with fewer parameters and better interpretability compared to coordinate-based MLPs.
</details>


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


