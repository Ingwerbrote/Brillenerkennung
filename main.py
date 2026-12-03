"""
Führt den Orchestrierungsprozess für die Brillenerkennung durch.
"""

from pathlib import Path
from orchestrator import Orchestrator
from parameters import PipelineParameters  

def main() -> None:
    input_dir = Path("raw_inputs")
    custom_profile_path = Path("configs/active_profile.json")

    if custom_profile_path.exists():
        params = PipelineParameters.load_from_json(custom_profile_path)
    else:
        params = PipelineParameters()

    orchestrator = Orchestrator(input_dir=input_dir, params=params)
    sample_image_path = input_dir / "sample_image.jpg"  # Beispielbildpfad
    verification_results = orchestrator.process_image(sample_image_path)

    for idx, result in enumerate(verification_results, start = 1):
        print(f"Ergebnis für Ausschnitt {idx}: Position = ({result.crop_info.x}, {result.crop_info.y}), Größe = ({result.crop_info.width}x{result.crop_info.height})")
        print(f"  Ist Brille: {result.is_glasses}")
        print(f"  Konfidenzscore: {result.confidence_score}")
        print(f"  Notizen: {result.notes}")


if __name__ == "__main__":
    main()