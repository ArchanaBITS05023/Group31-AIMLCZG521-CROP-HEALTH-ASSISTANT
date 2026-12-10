# src/app.py
from src.config import settings
from src.orchestrator import CropHealthOrchestrator


def run_cli() -> None:
    orchestrator = CropHealthOrchestrator()
    print(f"=== {settings.app_name} ===")
    print("Describe your crop, symptoms, and affected area (or 'reset' / 'exit').\n")

    while True:
        try:
            user_input = input("Farmer/Scout: ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nGoodbye!")
            break

        if user_input.lower() in {"exit", "quit", "bye"}:
            print("Goodbye!")
            break

        result = orchestrator.handle_turn(user_input)
        print(f"Assistant:\n{result['reply']}\n")


if __name__ == "__main__":
    run_cli()