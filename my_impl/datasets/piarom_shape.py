import os
from .utils import Datum, DatasetBase
from .oxford_pets import OxfordPets

template = ['a photo of a {} Piarom date, a type of date fruit.']

CLASS_MAP = {
    'degree1': 'grade 1 premium',
    'degree2': 'grade 2 standard',
    'degree3': 'grade 3',
    'kade': 'small stunted',
    'lehide': 'crushed bruised'
}

class PiaromShape(DatasetBase):
    dataset_dir = 'Piarom_Shape_Ameri_3'

    def __init__(self, root, num_shots):
        if root:
            if os.path.basename(os.path.normpath(root)) != self.dataset_dir:
                self.dataset_dir = os.path.join(root, self.dataset_dir)
            else:
                self.dataset_dir = root
        else:
            if os.path.exists(os.path.join('FewShotData', self.dataset_dir)):
                self.dataset_dir = os.path.join('FewShotData', self.dataset_dir)
            elif os.path.exists(os.path.join('..', 'FewShotData', self.dataset_dir)):
                self.dataset_dir = os.path.join('..', 'FewShotData', self.dataset_dir)
                
        self.template = template
        
        raw_dir = os.path.basename(os.path.normpath(self.dataset_dir))
        split_filenames = [
            f'split_zhou_{raw_dir}.json',
            f'split_zhou_{self.__class__.__name__}.json',
            'split_zhou.json'
        ]
        split_path = None
        for fn in split_filenames:
            candidate = os.path.join(self.dataset_dir, fn)
            if os.path.exists(candidate):
                split_path = candidate
                break
            candidate_data = os.path.join('data', raw_dir, fn)
            if os.path.exists(candidate_data):
                split_path = candidate_data
                break

        if split_path and os.path.exists(split_path):
            all_items, _, _ = OxfordPets.read_split(split_path, self.dataset_dir)
        else:
            all_items = self.read_data(os.path.join(self.dataset_dir, 'test'))
            split_dst = os.path.join(self.dataset_dir, f'split_zhou_{raw_dir}.json')
            try:
                OxfordPets.save_split(all_items, [], all_items, split_dst, self.dataset_dir)
            except Exception:
                pass

        train, test = self.generate_fewshot_train_test(all_items, num_shots=num_shots)
        super().__init__(train_x=train, val=test, test=test)
    
    def read_data(self, dir_path):
        items = []
        classes = sorted([d for d in os.listdir(dir_path) if os.path.isdir(os.path.join(dir_path, d))])
        label_map = {classname: i for i, classname in enumerate(classes)}
        
        for classname in classes:
            class_dir = os.path.join(dir_path, classname)
            label = label_map[classname]
            
            # Map Fingilish names to descriptive English for the prompt
            english_classname = CLASS_MAP.get(classname, classname)
            
            for img_name in sorted(os.listdir(class_dir)):
                if not img_name.startswith('.'):
                    impath = os.path.join(class_dir, img_name)
                    item = Datum(
                        impath=impath,
                        label=label,
                        classname=english_classname
                    )
                    items.append(item)
        return items
