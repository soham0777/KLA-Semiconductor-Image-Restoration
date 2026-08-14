import json
import matplotlib
matplotlib.use('Agg')

def test_notebook():
    nb_path = "notebooks/KLA_Semiconductor_Image_Restoration_Colab.ipynb"
    with open(nb_path, "r", encoding="utf-8") as f:
        nb = json.load(f)
        
    code_cells = [c for c in nb["cells"] if c["cell_type"] == "code"]
    print(f"[TEST] Executing {len(code_cells)} code cells sequentially in headless mode...")
    
    exec_globals = {}
    
    for idx, cell in enumerate(code_cells, 1):
        code = "".join(cell["source"])
        print(f"\n--- Executing Code Cell {idx}/{len(code_cells)} ---")
        try:
            exec(code, exec_globals)
            print(f"[SUCCESS] Cell {idx} executed cleanly!")
        except Exception as e:
            print(f"[ERROR] Cell {idx} failed: {e}")
            raise e

if __name__ == "__main__":
    test_notebook()
