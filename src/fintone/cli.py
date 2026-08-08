from pathlib import Path

import typer

from fintone.baseline import train_baseline
from fintone.data import prepare
from fintone.evaluate import evaluate_predictions

app = typer.Typer(no_args_is_help=True)


@app.command("prepare")
def prepare_command(config: Path = Path("configs/data.yaml")) -> None:
    typer.echo(prepare(config))


@app.command("baseline")
def baseline_command(
    dataset_dir: Path = Path("data/processed"), output_dir: Path = Path("artifacts/baseline")
) -> None:
    typer.echo(train_baseline(dataset_dir, output_dir))


@app.command("train")
def train_command(config: Path = Path("configs/train.yaml")) -> None:
    from fintone.train import train

    typer.echo(train(config))


@app.command("evaluate")
def evaluate_command(config: Path = Path("configs/eval.yaml")) -> None:
    typer.echo(evaluate_predictions(config))


@app.command("predict")
def predict_command(text: str, model_path: Path = Path("artifacts/fintone-lora")) -> None:
    from fintone.inference import FinTonePredictor

    typer.echo(FinTonePredictor(model_path).predict(text).model_dump_json(indent=2))


if __name__ == "__main__":
    app()
