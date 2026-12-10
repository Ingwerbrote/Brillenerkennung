"""
Führt den Orchestrierungsprozess für die Brillenerkennung durch.
"""

from pathlib import Path
import cv2

from src.orchestrator import Orchestrator
from src.parameters import VerificationParameters


def main() -> None:
    input_dir = Path("glasses_verrification/raw_inputs")
    custom_profile_path = Path("configs/active_profile.json")

    if custom_profile_path.exists() and custom_profile_path.stat().st_size > 0:
        params = VerificationParameters.load_from_json(custom_profile_path)
    else:
        params = VerificationParameters()

    orchestrator = Orchestrator(input_dir=input_dir, params=params)
    sample_image_path = input_dir / "positive" / "DSCF0459.JPG"
    verification_results, overlaid_bgr = orchestrator.process_image_with_overlay(sample_image_path)

    for idx, result in enumerate(verification_results, start=1):
        print(
            f"Ergebnis für Ausschnitt {idx}: Position = ({result.crop_info.delta_x}, {result.crop_info.delta_y}), "
            f"Größe = ({result.crop_info.width}x{result.crop_info.height})"
        )
        print(f"  Ist Brille: {result.is_glasses}")
        print(f"  Konfidenzscore: {result.confidence_score}")
        print(f"  Canny-Binärbild zurückgegeben: {result.canny_edge_map is not None}")
        print(f"  Notizen: {result.notes}")

    if any(r.is_glasses and r.canny_edge_map is not None for r in verification_results):
        out_dir = Path(params.debug.output_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        out_path = out_dir / f"{sample_image_path.stem}_canny_overlay.png"
        cv2.imwrite(str(out_path), overlaid_bgr)
        print(f"Canny-Overlay auf Originalbild gespeichert unter: {out_path}")


if __name__ == "__main__":
    main()