# Network Commodity Flow (`ncf`)
    Authors: Jordan Sheppard and Griffin Smith
    Institution: University of Arizona
    Course: SIE 649 - Stochastic Programming
    Semester: Fall 2026

## Project Overview
This project aims to provide an experimentation and simulation framework for solving stochastic, 2-stage network commodity flow problems.

## Project Background
This code is part of our group final project for SIE 649.
Our write up will be attached to the repository when it is finished.

## Installation 
Installing and running this code can be accomplished by cloning this repository from github and installing the dependencies listed in `pyproject.toml`. 
The easiest way is to use `uv`, which natively understands the `pyproject.toml` format.
However, feel free to use any other method that works for you.

0. Download the `uv` CLI tool.
1. Clone this repository from github
2. After navigating to the root of this repository, run `uv sync`. This will automatically create a virtual environment in this repository with the proper version of Python, along with any package dependencies needed for this code to run.


## Running Code
Whenever you would like to run code, if you're using the suggested `uv` workflow, use the command 
```
uv run <path/to/script.py>
```
