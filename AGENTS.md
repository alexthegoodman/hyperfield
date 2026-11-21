# Hyperfield

Hi! Let's get started on this new project. It will be an important contribution to the community, as it solves real gaps in adopting machine learning as a skill.

Hypercube:
The home of Hyperbook and Hyperfield. We will focus on Hyperfield at first, and build Hyperbook later.

Hyperbook:
Like Jupyter but for JavaScript, good for step by step inputs and visual outputs for eLearning scenarios.

Hyperfield:
We want to build a new TypeScript library called Hyperfield. It will be like TensorFlow.js, with a PyTorch-style API, very lightweight, easy to use visualizations, WebGPU-first. Meant for basic NNs at first, and more variations over time. Can do full training as well as inference. 
Each component is intuitive and easy to pull out and tinker with independently, such as in an embedded visualization widget for an eLearning course! As one of the target use cases for Hyperfield is eLearning scenarios. 
Hyperfield should be highly performant, but it's main goals are usability, niche variety, and flexibility. For example, it will have N-Grammer first-class. Flash Attention first-class. But these are not needed for the initial version.
Progress bars, training visualizations, and component visualizations are all first-class. Logs and dataloading are greatly assisted for many data types and log types.
People who need only reasonable speed but also broad cross-platform training (not just CUDA or other reqs) can choose Hyperfield. The alternatives are things like Rust's Burn, which is a bigger barrier to entry for newcomers. Lots of people would prefer this, the potentially easiest and most broadly compatible ML training framework. I will ultimately use it to replace Rust's Burn framework in my own workflow, at least on local training runs. I'll still use PyTorch on Runpod, because in that case, CUDA-optimized is prefered.
We want powerful TypeScript typings in Hyperfield, modern features. We want to make sure that releasing or disposing of resources is not manual by leveraging modern TypeScript. We want some kind of Fusion so we can achieve good throughput, but it is not strictly necessary early on depending on the work involved.
With the visualizations, it will be remarkably easy to produce your own training dashboard, so it's good beyond just eLearning scenarios.
We want good, high quality automated testing throughout to ensure reliability.
Visualizations themselves can be either WebGPU or React, I haven't considered all the trade-offs yet.