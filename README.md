# Evolutionary Computing - Lab 7
## Ant Colony Optimization (ACO): Ant System & Max-Min Ant System

This repository contains the implementation of Ant Colony Optimization (ACO) algorithms, specifically the **Ant System (AS)** and **Max-Min Ant System (Max-Min AS)**, applied to the Traveling Salesman Problem (TSP).

### Project Structure
- **/backend**: Python FastAPI server implementing the ACO algorithms.
- **/frontend**: Vite + React application for visualizing the algorithm's performance and results.
- **EC_Lab7_ACO_AS_MaxMin.docx**: Lab report and analysis.

### How to Run

#### 1. Backend (Python/FastAPI)
```bash
cd backend
pip install -r requirements.txt
python main.py
```

#### 2. Frontend (React/Vite)
```bash
cd frontend
npm install
npm run dev
```

### Features
- Visualization of TSP cities and optimal paths.
- Comparison between Ant System and Max-Min Ant System.
- Dynamic parameter adjustment (Alpha, Beta, Evaporation Rate, etc.).
