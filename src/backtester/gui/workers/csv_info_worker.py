from PyQt6.QtCore import QObject, pyqtSignal

from backtester.data.providers.csv import CSVDataProvider


class CSVInfoWorker(QObject):

    completed = pyqtSignal(object)
    failed = pyqtSignal(str)
    finished = pyqtSignal()

    def __init__(self, file_path: str) -> None:
        super().__init__()
        self._file_path = file_path

    def run(self) -> None:
        try:
            provider = CSVDataProvider(self._file_path)
            file_info = provider.get_file_info()

            self.completed.emit(file_info)

        except Exception as error:
            self.failed.emit(str(error))

        finally:
            self.finished.emit()