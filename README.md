Installation

Clone the repository
git clone <your-repository-url>
cd <your-project-folder>

Create a virtual environment (recommended)
python -m venv venv
source venv/bin/activate
Windows: venv\Scripts\activate

Install dependencies
pip install -r requirements.txt
////////////////
Model Setup
Place your trained YOLOv8 model weights at:
runs/detect/train4/weights/best.pt

If your model is located elsewhere, update this line in the code:
model = YOLO("runs/detect/train4/weights/best.pt")
///////////////////////
Running the App

Start the Streamlit application with:
streamlit run app.py

How It Works

User uploads a video

User selects object classes to track

Each frame is processed using YOLOv8 tracking

Objects are assigned persistent IDs

Results are displayed in real time in the Streamlit UI
/////////////////////////
This app processes uploaded videos only

Performance depends on video resolution and system hardware

Tracking uses YOLOv8’s built-in tracker with persist=True
