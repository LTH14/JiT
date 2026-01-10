import json, os, shutil


def unpack(base_dir, 
           target_dir, 
           val='ILSVRC2012_img_val.tar',
           class_json='ImageNet_class_index.json',
           val_label='ImageNet_val_label.txt'):
    
    # path
    val_dir   = os.path.join(base_dir, val)
    json_dir  = os.path.join(base_dir, class_json)
    txt_dir   = os.path.join(base_dir, val_label)

    target_val_dir   = os.path.join(target_dir, 'val')

    # dictionary for class to num
    class2num = {}
    with open(json_dir) as json_file:
        json_data = json.load(json_file)
        for num in json_data:
            class2num[json_data[num][0]] = num
    
    # unzip val dataset
    shutil.unpack_archive(val_dir, target_val_dir)
    with open(txt_dir, 'r') as txt_file:
        lines = txt_file.readlines()
        for line in lines:
            val_img, class_ = line.split()
            if not os.path.exists(os.path.join(target_val_dir, class2num[class_])):
                os.mkdir(os.path.join(target_val_dir, class2num[class_]))
            
            shutil.move(os.path.join(target_val_dir, val_img),
                        os.path.join(target_val_dir, class2num[class_]))


if __name__ == '__main__':
    base_dir   = '/vast/le/JiT/dataset'
    target_dir = '/vast/le/JiT/dataset/ImageNet'
    unpack(base_dir, target_dir)