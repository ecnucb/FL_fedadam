import flwr as fl
from client import FlowerClient
from server import weighted_average, fit_config
from flwr.client import Client, ClientApp
from flwr.simulation import run_simulation
from flwr.server import ServerApp, ServerConfig, ServerAppComponents
from flwr.common import Context
import argparse
from client import Net
import numpy as np
from typing import Dict, List, Optional, Tuple
from flwr.common import ndarrays_to_parameters

parser = argparse.ArgumentParser(description="Flower")
parser.add_argument(
    "--round",
    type=int,
    default=10,
    help="Partition of the dataset divided into 3 iid partitions created artificially.",
)
parser.add_argument(
    "--n",
    type=int,
    default=2,
    help="The number of clients in total",
)
parser.add_argument(
    "--dataset",
    type=str,
    default="CIFAR10",
    help="Dataset: [CIFAR10]",
)
parser.add_argument(
    "--data_split",
    type=str,
    default="iid",
    help="iid",
)
parser.add_argument(
    "--local_epochs",
    type=int,
    default=1,
    help="local epochs",
)

parser.add_argument(
    "--strategy",
    type=str,
    default="FedAvg",
    choices=["FedAvg", "FedAdam"],
    help="Federated learning strategy: FedAvg or FedAdam",
)
n = parser.parse_args().n
data_split = parser.parse_args().data_split
dataset = parser.parse_args().dataset
local_epochs = parser.parse_args().local_epochs
rounds = parser.parse_args().round
strategy_name = parser.parse_args().strategy

def client_fn(context: Context) -> Client:
    node_id = context.node_config["partition-id"]-1
    return FlowerClient(node_id, data_split, dataset, local_epochs, n).to_client()


def get_parameters(net) -> List[np.ndarray]:
    return [val.cpu().numpy() for _, val in net.state_dict().items()]

def server_fn(context: Context) -> ServerAppComponents:
    # Create FedAvg strategy
    if strategy_name == "FedAdam":
        strategy = fl.server.strategy.FedAdam(
            on_fit_config_fn=fit_config,
            on_evaluate_config_fn=fit_config,
            initial_parameters=ndarrays_to_parameters(get_parameters(Net())),
            evaluate_metrics_aggregation_fn=weighted_average,
            eta=1e-2,  # Learning rate for server-side Adam optimizer
            eta_l=0.0316,  # Client-side learning rate
            beta_1=0.9,  # Momentum parameter
            beta_2=0.99,  # Second moment parameter
            tau=1e-3,  # Regularization term
        )
    else:
        strategy = fl.server.strategy.FedAvg(
            on_fit_config_fn=fit_config,
            on_evaluate_config_fn=fit_config,
            initial_parameters=ndarrays_to_parameters(get_parameters(Net())),
            evaluate_metrics_aggregation_fn=weighted_average
    )
    config = ServerConfig(num_rounds=rounds)
    return ServerAppComponents(strategy=strategy, config=config)


client = ClientApp(client_fn=client_fn)
server = ServerApp(server_fn=server_fn)

# Run simulation
run_simulation(
    server_app=server,
    client_app=client,
    num_supernodes=n,
    backend_config={"client_resources": None}
)