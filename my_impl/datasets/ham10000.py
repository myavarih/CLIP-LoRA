import os
from .utils import DatasetBase
from .oxford_pets import OxfordPets

template = ['a dermatoscopic photo showing {}.']

class HAM10000(DatasetBase):

    dataset_dir = 'HAM10000'

    def __init__(self, root, num_shots):
        if not root:
            for cand in ['/kaggle/working/data', 'data', './data', '.']:
                if os.path.exists(os.path.join(cand, self.dataset_dir)):
                    root = cand
                    break
        self.dataset_dir = os.path.join(root, self.dataset_dir)
        self.image_dir = os.path.join(self.dataset_dir, 'images')
        self.split_path = os.path.join(self.dataset_dir, 'split_zhou_HAM10000.json')

        self.template = template

        train, val, test = OxfordPets.read_split(self.split_path, self.image_dir)
        n_shots_val = min(num_shots, 4)
        val = self.generate_fewshot_dataset(val, num_shots=n_shots_val)
        train = self.generate_fewshot_dataset(train, num_shots=num_shots)

        super().__init__(train_x=train, val=val, test=test)
