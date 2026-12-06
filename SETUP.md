# Setup

Run these commands from the repository root with Python 3.11 or newer available.

1. Create and activate a virtual environment:

   ```sh
   python3 -m venv .venv
   source .venv/bin/activate
   ```

2. Install the editable package and test dependencies:

   ```sh
   python -m pip install -e '.[dev]'
   ```

3. Verify the package can be imported:

   ```sh
   python -c "import poker_bot; print(poker_bot.__name__)"
   ```

4. Run correctness tests:

   ```sh
   python -m pytest -q
   ```

For a runtime-only install, use `python -m pip install -r requirements.txt`.
The environment uses PokerKit 0.7.8. Training and application commands will be added with their implementations.
