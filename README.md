# GPUCADforAM_dev

![Lattice Analysis Demo](https://github.com/DESIGN4ADDITIVE/GPUCADforAM/blob/main/Outputs/Lattice_Analysis.gif "GPUCADforAM")
   

This software application helps you in creating implicit CAD models (currently primitves), topology optimised structure (currently structural and thermal ) , lattice structures that can rotate, bend and change its size and shape spatially and export the data in '.obj' format.

## Implicit Modelling 
Uses mathematical equation to create field. Using Isosurface Extraction (Marching Cube Alogrithm) user intended geometry is extracted. 

## Topology Optimisation

Finding the optimal material layout based on the physics of the process.

[![IMAGE ALT TEXT](http://img.youtube.com/vi/ZD8yHY7V3Yw/0.jpg)](http://www.youtube.com/watch?v=ZD8yHY7V3Yw "GPUCADforAM")


## Spatially Varying Lattice

Distributing lattice structure in 3D space by changing it shape and size while maintaining the topology.


This software had complied and ran in Ubuntu 22.04.4 LTS (jammy). 

Users should have a GPU device with atleast 8 gb memory. It may run on lower end GPU's for low grid resolution but have not tested.


## Prerequisite
1. Operating System- Ubuntu 26.04
2. Install Nvidia Driver (Version - 620.73.04) 
3. Install CUDA Toolkit (Version 13.5)
4. Install GLFW 
   'sudo apt install libglfw3 libglfw3-dev'
5. Install glslc
   'sudo apt install glslc'
5. Download and Extract VulkanSDK in 'Download' folder (Version vulkansdk-linux-x86_64-1.4.363.1.tar.xz). If not in Download folder paste the path before '/1.4.363.1/x86_64/bin' , '/1.4.363.1/x86_64/lib' and '/1.4.363.1/setup-env.sh' in 'Makefile' line 36, 37 and 287 respectively.

For more details please check DEPENDENCIES.md file.

## Download and Compilation 
1. Select a folder or directory
2. Use ' git clone https://github.com/DESIGN4ADDITIVE/GPUCADforAM.git' or download the "zip" folder and extract it in the folder(directory) selected.
3. Select and open the  directory 'GPUCADforAM'.
4. Open a terminal inside 'GPUCADforAM' folder.
5. In the ' Makefile ' provide the location of ' nvcc ' compiler in CUDA_PATH. (usually in ' /usr/local/cuda ')
6. In the ' Makefile ' provide the compute capability value in 'CURRENT_SM ' (here 8.9 so '89'). You can either use the link ' https://developer.nvidia.com/cuda-gpus ' or the command ' nvidia-smi --query-gpu=gpu_name,compute_cap --format=csv '
7. Next type ' make all '
8. Check for an output you get in the terminal  message is ' Compilation Completed! ' for a successful compilation.
9. Type 'make test'. App Wiindow will open and user can start working


## Support DESIGN4ADDITIVE

If you wish to support **GPUCADforAM** opensource project , You are Welcome! 

## Demo - Installation 



## Demo - Primitive Modelling

[![IMAGE ALT TEXT](http://img.youtube.com/vi/_qA05n181Pw/0.jpg)](http://www.youtube.com/watch?v=_qA05n181Pw "GPUCADforAM")

## Demo - Structural Optimisation

[![IMAGE ALT TEXT](http://img.youtube.com/vi/m5oydEWScqc/0.jpg)](http://www.youtube.com/watch?v=m5oydEWScqc "GPUCADforAM")

## Demo - Unit Lattice generation

[![IMAGE ALT TEXT](http://img.youtube.com/vi/_DCmOFsKEww/0.jpg)](http://www.youtube.com/watch?v=_DCmOFsKEww "GPUCADforAM")

## Demo - Spatial Lattice generation

[![IMAGE ALT TEXT](http://img.youtube.com/vi/Lea2-YQPNkc/0.jpg)](http://www.youtube.com/watch?v=Lea2-YQPNkc "GPUCADforAM")


