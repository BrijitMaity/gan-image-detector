import pandas as pd
from pathlib import Path
from datetime import datetime
import logging
from typing import List, Dict

logger = logging.getLogger(__name__)

class Reporter:
    def __init__(self, output_file: Path = Path("output/detection_results.xlsx")):
        self.output_file = Path(output_file)
        self.output_file.parent.mkdir(parents=True, exist_ok=True)

    def save_report(self, results_data: List[Dict]):
        if not results_data:
            return

        try:
            df = pd.DataFrame(results_data)
            df['Timestamp'] = datetime.now().strftime("%Y-%m-%d %H:%M:%S")

            if self.output_file.exists():
                with pd.ExcelWriter(self.output_file, mode='a', engine='openpyxl', if_sheet_exists='overlay') as writer:
                    try:
                        existing_df = pd.read_excel(self.output_file)
                        final_df = pd.concat([existing_df, df], ignore_index=True)
                        final_df.to_excel(writer, index=False, sheet_name='Sheet1')
                    except ValueError:
                        # Fallback if empty or corrupted
                        df.to_excel(writer, index=False, sheet_name='Sheet1')
            else:
                df.to_excel(self.output_file, index=False, sheet_name='Sheet1')
            
            logger.info(f"Report successfully saved to {self.output_file}")
            
        except Exception as e:
            logger.error(f"Failed to save report to {self.output_file}: {e}")
