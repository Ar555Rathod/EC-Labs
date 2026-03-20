"""
FastAPI backend for ACO Lab 7 – Ant System & Max-Min Ant System for TSP.
"""

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field
from typing import List, Optional
from aco import ant_system, max_min_ant_system

app = FastAPI(title="ACO Lab 7 API", version="1.0.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Default 5x5 distance matrix from the lab document
DEFAULT_DISTANCE_MATRIX = [
    [0, 10, 15, 20, 25],
    [10, 0, 35, 25, 30],
    [15, 35, 0, 30, 20],
    [20, 25, 30, 0, 15],
    [25, 30, 20, 15, 0],
]

DEFAULT_INITIAL_PHEROMONE = 0.1


class ACORequest(BaseModel):
    distance_matrix: List[List[float]] = Field(default=DEFAULT_DISTANCE_MATRIX)
    n_ants: int = Field(default=10, ge=1)
    n_iterations: int = Field(default=100, ge=1)
    alpha: float = Field(default=1.0, ge=0)
    beta: float = Field(default=2.0, ge=0)
    rho: float = Field(default=0.5, ge=0, le=1)
    Q: float = Field(default=1.0, ge=0)
    initial_pheromone: float = Field(default=DEFAULT_INITIAL_PHEROMONE, ge=0)


class MMASRequest(ACORequest):
    tau_min: float = Field(default=0.01, ge=0)
    tau_max: Optional[float] = Field(default=None)


class CompareRequest(BaseModel):
    distance_matrix: List[List[float]] = Field(default=DEFAULT_DISTANCE_MATRIX)
    n_ants: int = Field(default=10, ge=1)
    n_iterations: int = Field(default=100, ge=1)
    alpha: float = Field(default=1.0, ge=0)
    beta: float = Field(default=2.0, ge=0)
    rho: float = Field(default=0.5, ge=0, le=1)
    Q: float = Field(default=1.0, ge=0)
    initial_pheromone: float = Field(default=DEFAULT_INITIAL_PHEROMONE, ge=0)
    tau_min: float = Field(default=0.01, ge=0)
    tau_max: Optional[float] = Field(default=None)


@app.get("/")
def root():
    return {"message": "ACO Lab 7 API is running"}


@app.post("/api/ant-system")
def run_ant_system(req: ACORequest):
    result = ant_system(
        distance_matrix=req.distance_matrix,
        n_ants=req.n_ants,
        n_iterations=req.n_iterations,
        alpha=req.alpha,
        beta=req.beta,
        rho=req.rho,
        Q=req.Q,
        initial_pheromone=req.initial_pheromone,
    )
    return result


@app.post("/api/max-min")
def run_mmas(req: MMASRequest):
    result = max_min_ant_system(
        distance_matrix=req.distance_matrix,
        n_ants=req.n_ants,
        n_iterations=req.n_iterations,
        alpha=req.alpha,
        beta=req.beta,
        rho=req.rho,
        Q=req.Q,
        initial_pheromone=req.initial_pheromone,
        tau_min=req.tau_min,
        tau_max=req.tau_max,
    )
    return result


@app.post("/api/compare")
def compare_algorithms(req: CompareRequest):
    as_result = ant_system(
        distance_matrix=req.distance_matrix,
        n_ants=req.n_ants,
        n_iterations=req.n_iterations,
        alpha=req.alpha,
        beta=req.beta,
        rho=req.rho,
        Q=req.Q,
        initial_pheromone=req.initial_pheromone,
    )
    mmas_result = max_min_ant_system(
        distance_matrix=req.distance_matrix,
        n_ants=req.n_ants,
        n_iterations=req.n_iterations,
        alpha=req.alpha,
        beta=req.beta,
        rho=req.rho,
        Q=req.Q,
        initial_pheromone=req.initial_pheromone,
        tau_min=req.tau_min,
        tau_max=req.tau_max,
    )
    return {
        "ant_system": as_result,
        "max_min": mmas_result,
    }
