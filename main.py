# ps_detector/main.py
import argparse
from .pipelines import main_workflow


def main():
    """
    Main entry point for the CNN PS Detector application.
    Currently, it directly triggers the main training and evaluation workflow.
    Can be extended to support different modes like 'train', 'predict', 'eval'.
    """
    parser = argparse.ArgumentParser(description="CNN-based Image Forgery Detection System")
    parser.add_argument(
        '--mode',
        type=str,
        default='workflow',
        choices=['workflow', 'predict'],
        help="Operation mode: 'workflow' to run the full train/search/eval pipeline, 'predict' for inference on new data."
    )
    # Add more arguments for prediction mode, e.g., --input-image, --output-dir

    args = parser.parse_args()

    if args.mode == 'workflow':
        print("Starting the main workflow...")
        main_workflow.run_main_workflow()
        print("Workflow finished.")
    elif args.mode == 'predict':
        print("Prediction mode is not yet implemented.")
        # Here you would add logic to load a model and predict on a single image or folder.
        pass


if __name__ == '__main__':
    main()

