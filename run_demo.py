"""Launch the standalone speech command recognition app."""

import argparse
from getpass import getpass
from pathlib import Path

from demo.inference import SpeechCommandEngine
from demo.app import build_app


def main():

    parser = argparse.ArgumentParser(

        description=(
            "CSE 475 Speech Command Recognition"
        )
    )

    parser.add_argument(

        "--device",

        choices=["auto", "cpu", "cuda"],

        default="auto"
    )

    parser.add_argument(

        "--port",

        type=int,

        default=7860
    )

    parser.add_argument(

        "--share",

        action="store_true",

        help="Create an authenticated Gradio share link"
    )

    parser.add_argument(

        "--check",

        action="store_true",

        help="Build and verify the application without launching"
    )

    args = parser.parse_args()

    selected_device = (
        None
        if args.device == "auto"
        else args.device
    )

    authentication = None

    if args.share and not args.check:

        password = getpass(
            "Create a temporary demo password: "
        )

        if len(password) < 12:

            parser.error(
                "Use a password of at least 12 characters."
            )

        authentication = (
            "demo",
            password
        )

    engine = SpeechCommandEngine(

        device=selected_device
    )

    app = build_app(engine=engine)

    print(
        "Loaded models:",
        len(engine.classical_models)
        + len(engine.deep_models)
    )

    print("Inference device:", engine.device)

    if args.check:

        config = app.get_config_file()

        print(
            "Application components:",
            len(config["components"])
        )

        print("APPLICATION CHECK: PASS")

        return

    root = Path(__file__).resolve().parent

    app.queue(
        default_concurrency_limit=1
    ).launch(

        server_name="127.0.0.1",

        server_port=args.port,

        share=args.share,

        auth=authentication,

        show_error=False,

        max_file_size="20mb",

        allowed_paths=[

            str(root / "demo/examples"),

            str(root / "figures")
        ],

        blocked_paths=[

            str(root / "models"),

            str(root / "config"),

            str(root / "data"),

            str(root / ".git")
        ]
    )


if __name__ == "__main__":

    main()
