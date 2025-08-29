# Donut-like Transformer (PDF to DOCX)
A simple model for direct PDF to DOCX conversion similar to the Donut model.

## How it works
1. Takes the PDF image; passes it through multiple layers of convolutional networks.
2. Converts the result to XML tokens with a Transformer model.

## Note
To train the model based on your own dataset, you need to place your data in the `data/` folder as follows:
1. Create 4 folders in the `data/` folder named `docxs/`, `pdfs/`, `images/`, `centents`
2. Run the script `docx-to-image.py`; this script will convert docx files to pdfs, images, and XML files and place them in their corresponding folders in `data/`.
3. Now you can train the model based on your own dataset.

## Contact
email: khmort80@gmail.com
