# Christmas-Tree
# 🎄 ASCII Christmas Tree in Python

A festive animated ASCII Christmas tree built with Python, featuring Christmas music and a fun visual experience. Bring some holiday spirit to your desktop with this little Python project! 🎅✨

## 🚀 Getting Started

### 1. Clone the Repository

Download or clone this repository to your local machine.

### 2. Select Your Python

In VS Code, press **Ctrl + Shift + P**, choose **Python: Select Interpreter**, and pick the Python version you want to use (usually the newest one listed).

### 3. Open a New Terminal

Go to **Terminal → New Terminal** in VS Code.

### 4. Install Required Libraries

Install NumPy and Pygame using:

```bash
py -m pip install numpy pygame
```

**Note:** If Pygame fails with a "building wheel" error, run the following command instead:

```bash
py -m pip install numpy pygame-ce
```

### 5. Run the Script

Run the Python file from the same terminal:

```bash
py christmas_tree.py
```

A window should open with the animated Christmas tree and music.

### 🎮 Controls

- **Esc** — Close the window
- **M** — Mute or unmute the music
- **R** — Restart the animation

### 🎵 Built-in Soundtrack

The script tries to download its music from `m4tools.org`.

To skip the download and use the built-in soundtrack, run:

```bash
py christmas_tree.py --synth
```

### 🛠️ Troubleshooting

If you still get `No module named 'numpy'`, run these two commands:

```bash
py -0p
py -c "import sys; print(sys.executable)"
```

These commands show which Python versions are installed and which Python interpreter the `py` command is using.

---

🎄 **Merry Christmas and Happy Coding!** ✨

