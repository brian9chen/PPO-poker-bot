# Setup

Run these commands from the repository root with Python 3 available.

1. Create and activate a virtual environment:

   ```sh
   python3 -m venv .venv
   source .venv/bin/activate
   ```

2. Install the editable package:

   ```sh
   python -m pip install -r requirements.txt
   ```

3. Verify the package can be imported:

   ```sh
   python -c "import poker_bot; print(poker_bot.__name__)"
   ```

The scaffold uses setuptools for packaging and has no runtime dependencies yet. Runtime requirements, supported Python versions, checkpoint loading, training commands, and application setup will be documented as those components are implemented.
