import os, re, bisect, gzip
import numpy as np
from src.util import instance_direction_rect, instance_direction_bottom_left, save, my_range, is_gzip_file

""" 
read LEF file, extract geometric information of cells and pins and save them in lef_dict. 

:param path: path to LEF file.
:param lef_dict: empty dict or dict from the other LEF.
:param unit: distance convert factors, e.g., unit = 1000, then 1000 in DEF equals 1 micron in LEF.
:return: lef_dict {cell_name:{pin:{pin_name:pin_rect}, 'size':[unit*w,unit*h]}}
"""
def read_lef(path, lef_dict, unit):
    with open(path, 'r') as read_file:
        cell_name = ''
        pin_name = ''
        rect_list_left = []
        rect_list_lower = []
        rect_list_right = []
        rect_list_upper = []
        READ_MACRO = False
        for line in read_file:
            if line.lstrip().startswith('MACRO'):
                READ_MACRO = True
                cell_name = line.split()[1]
                lef_dict[cell_name] = {}
                lef_dict[cell_name]['pin'] = {}


            if READ_MACRO:
                if line.lstrip().startswith('SIZE'):
                    l = re.findall(r'-?\d+\.?\d*e?-?\d*?', line)
                    lef_dict[cell_name]['size'] = [unit * float(l[0]), unit * float(l[1])] # size [unit*w,unit*h]

                elif line.lstrip().startswith('PIN'):
                    pin_name = line.split()[1]


                elif line.lstrip().startswith('RECT'):
                    l = line.split()
                    rect_list_left.append(float(l[1]))
                    rect_list_lower.append(float(l[2]))
                    rect_list_right.append(float(l[3]))
                    rect_list_upper.append(float(l[4]))
                
                elif line.lstrip().startswith('END %s\n' % pin_name):
                    rect_left = min(rect_list_left) * unit
                    rect_lower = min(rect_list_lower) * unit
                    rect_right = max(rect_list_right) * unit
                    rect_upper = max(rect_list_upper) * unit
                    lef_dict[cell_name]['pin'][pin_name] = [rect_left, rect_lower, rect_right, rect_upper] # pin_rect
                    rect_list_left = []
                    rect_list_lower = []
                    rect_list_right = []
                    rect_list_upper = []

    return lef_dict


def read_lef_pin_map(path, lef_dic, unit):
    with open(path, 'r') as read_file:
        cell_name = ''
        pin_name = ''
        READ_MACRO = False

        for line in read_file:
            if line.lstrip().startswith('MACRO'):
                cell_name = line.split()[1]
                lef_dic[cell_name] = {}
                lef_dic[cell_name]['pin'] = {}
                READ_MACRO = True

            if READ_MACRO:

                if line.lstrip().startswith('SIZE'):
                    l = re.findall(r'-?\d+\.?\d*e?-?\d*?', line)
                    lef_dic[cell_name]['size'] = [unit * float(l[0]), unit * float(l[1])]

                elif line.lstrip().startswith('PIN') or line.lstrip().startswith('OBS'):
                    if line.lstrip().startswith('OBS'):
                        pin_name = 'OBS'
                    else:
                        pin_name = line.split()[1]
                    lef_dic[cell_name]['pin'][pin_name] = {}

                elif line.lstrip().startswith('LAYER'):
                    pin_layer = line.split()[1]
                    lef_dic[cell_name]['pin'][pin_name][pin_layer] = []

                elif line.lstrip().startswith('RECT'):
                    l = line.split()
                    lef_dic[cell_name]['pin'][pin_name][pin_layer].append([float(l[1])* unit,float(l[2])* unit,float(l[3])* unit,float(l[4])* unit])

    return lef_dic


class ReadInnovusOutput:
    def __init__(self, root_dir, arg, save_name, lef_dict, lef_dict_jnet=None):
        self.save_name = save_name
        self.save_path = arg.save_path
        self.unit = arg.unit
        
        # Path for LEF/DEF and reports from Innovus.
        self.lef_dict = lef_dict
        self.lef_dict_jnet = lef_dict_jnet
        self.root_dir = root_dir 
        self.place_def_path = os.path.join(root_dir, arg.place_def_name)
        self.route_def_path = os.path.join(root_dir, arg.route_def_name)
        self.twf_path = os.path.join(root_dir, arg.twf_rpt_name)
        self.power_path = os.path.join(root_dir, arg.power_rpt_name)
        self.ir_path = os.path.join(root_dir, arg.ir_rpt_name)
        
        # The LEF/DEF we released are scaled, and it can be reverted with the scaling factor (arg.scaling). 
        # Contact us with email to get the scaling factor if you need to revert the scaling.         
        if not arg.scaling:
            self.scaling = 1
        else:
            self.scaling = arg.scaling
        
        self.die_area = None                   # Total area of die (chip). Currently not used.
        self.gcell_size = [-1,-1]              # Number of Gcell grids.
        self.gcell_coordinate_x = []           # Coordinate of Gcell grids in DEF.
        self.gcell_coordinate_y = []
        # The geometric information of all instances(cells)/nets/pins from DEF.
        # We need to read both route DEF and place DEF as the instances may be changed due to optDesign.
        self.route_instance_dict = {}   # contains information of instances {inst_name:[std_cell_name, [inst_location_w/h], inst_direction]}
        self.route_net_dict = {}        # contains instance names and pin names in each nets {net_name:[pin_names]}
        self.route_pin_dict = {}        # contains information of IO pins {pin_name{'layer':layer, 'rect':rect, 'location':location, 'direction':direction}}
        self.place_instance_dict = {}   # same as route
        self.place_net_dict = {}
        self.place_pin_dict = {}

        self.cell_density=None

        # IR drop features.
        self.n_time_window = int(arg.n_time_window)
        self.tw_dict = {}
        self.power_dict = {}

        self.power_t = None
        self.power_i = None
        self.power_s = None
        self.power_sca = None
        self.power_all = None
        self.ir_map = None
        
    """
    Read DEF dumped after placement
    get macro_region (routability feature), place_instance_dict, place_net_dict and place_pin_dict.
    """

    def read_place_def(self):
        if is_gzip_file(self.place_def_path):
            read_file = gzip.open(self.place_def_path,"rt")
        else:
            read_file = open(self.place_def_path,"r")

        READ_MACROS = False
        READ_NETS = False
        READ_PINS = False
        macro_map = np.zeros(self.gcell_size)
        macro_map_with_halo = np.zeros(self.gcell_size)
        net = ''
        for line in read_file:
            line = line.lstrip()
            if line.startswith("DIEAREA"):
                die_coordinate = re.findall(r'\d+', line)
                self.die_area = (int(die_coordinate[2]), int(die_coordinate[3]))
            elif line.startswith("COMPONENTS"):
                READ_MACROS = True
            elif line.startswith("END COMPONENTS"):
                READ_MACROS = False
            elif line.startswith("NETS"):
                READ_NETS =True
            elif line.startswith("END NETS") or line.startswith("SPECIALNETS"):
                READ_NETS = False
            elif line.startswith('PIN'):
                READ_PINS =True
            elif line.startswith('END PINS'):
                READ_PINS = False

            if READ_MACROS:                                         # get macro_region (routability feature)
                if "FIXED" in line:
                    instance = line.split()
                    l = instance.index('(')
                    coordinate = (int(instance[l + 1]), int(instance[l + 2]))
                    self.place_instance_dict[instance[1]] = [instance[2], coordinate, instance[l+4]]
                    x_y_lower_left_gcell, x_y_upper_right_gcell, x_y_lower_left, x_y_upper_right = self.get_macro_region(line, coordinate, self.lef_dict[instance[2]]['size'])
                    macro_map[x_y_lower_left_gcell[0]:x_y_upper_right_gcell[0], x_y_lower_left_gcell[1]:x_y_upper_right_gcell[1]] = np.ones([x_y_upper_right_gcell[0] - x_y_lower_left_gcell[0], x_y_upper_right_gcell[1] - x_y_lower_left_gcell[1]])

                elif line.lstrip().startswith('+ HALO'):
                    l = line.split()
                    halo = [int(l[2]), int(l[3]), int(l[4]), int(l[5])]
                    x_y_lower_left = [x_y_lower_left[0] - halo[0], x_y_lower_left[1] - halo[1]]
                    x_y_upper_right = [x_y_upper_right[0] + halo[2], x_y_upper_right[1] + halo[3]]
                    x_y_lower_left_gcell[0] = bisect.bisect_left(self.gcell_coordinate_x, x_y_lower_left[0])    # map to gcell grids
                    x_y_lower_left_gcell[1] = bisect.bisect_left(self.gcell_coordinate_y, x_y_lower_left[1])   
                    x_y_upper_right_gcell[0] = bisect.bisect_left(self.gcell_coordinate_x, x_y_upper_right[0])
                    x_y_upper_right_gcell[1] = bisect.bisect_left(self.gcell_coordinate_y, x_y_upper_right[1])
                    macro_map_with_halo[x_y_lower_left_gcell[0]:x_y_upper_right_gcell[0], x_y_lower_left_gcell[1]:x_y_upper_right_gcell[1]] = np.ones([x_y_upper_right_gcell[0] - x_y_lower_left_gcell[0], x_y_upper_right_gcell[1] - x_y_lower_left_gcell[1]])
                elif "PLACED" in line:                              # get place_instance_dict             
                    instance = line.split()
                    l = instance.index('(')
                    if instance[1]=='(':
                        print(line)
                    self.place_instance_dict[instance[1]] = [instance[2], (int(instance[l+1]), int(instance[l+2])), instance[l+4]]
            if READ_NETS:                                           # get route_net_dict
                if line.startswith('-'):
                    net = line.split()[1]
                    self.place_net_dict[net] = []
                elif line.startswith('('):                          # get pin names in each net
                    l = line.split()
                    n = 0
                    for k in l:
                        if k == '(':
                            self.place_net_dict[net].append([l[n+1], l[n+2]])
                        n += 1
            if READ_PINS:                                           # get place_pin_dict (for primary IO pins)
                if line.startswith('-'):
                    pin = line.split()[1]
                elif line.strip().startswith('+ LAYER'):
                    pin_rect = re.findall(r'\d+', line)
                    self.place_pin_dict[pin] = [int(pin_rect[-4]), int(pin_rect[-3]), int(pin_rect[-2]), int(pin_rect[-1])]
        self.macro_map = macro_map
        self.macro_map_with_halo = macro_map_with_halo
        save(self.save_path, 'macro_region', self.save_name, self.macro_map_with_halo) # save macro_region feature
        read_file.close()

    def get_macro_region(self, line, x_y, area): # function used by read_place_def
        x_y_lower_left = [int(x_y[0]), int(x_y[1])]
        x_y_lower_left_gcell = []
        x_y_upper_right_gcell = []
        x_y_lower_left_gcell.append(bisect.bisect_left(self.gcell_coordinate_x, x_y_lower_left[0]))
        x_y_lower_left_gcell.append(bisect.bisect_left(self.gcell_coordinate_y, x_y_lower_left[1]))
        direction = instance_direction_rect(line)
        x_y_upper_right = [x_y_lower_left[0] + area[0] * direction[0] + area[1] * direction[1], x_y_lower_left[1] + area[0] * direction[2] + area[1] * direction[3]]
        x_y_upper_right_gcell.append(bisect.bisect_left(self.gcell_coordinate_x, x_y_upper_right[0]))
        x_y_upper_right_gcell.append(bisect.bisect_left(self.gcell_coordinate_y, x_y_upper_right[1]))
        return x_y_lower_left_gcell, x_y_upper_right_gcell, x_y_lower_left, x_y_upper_right

    """
    Read DEF dumped after global routing (after detailed routing recommended), 
    get gcell_coordinate, route_instance_dict, route_net_dict and route_pin_dict.
    """

    def read_route_def(self):
        self.gcell_size= [-1,-1]
        self.gcell_coordinate_x = []
        self.gcell_coordinate_y = []
        GCELLX = []
        GCELLY = []
        if is_gzip_file(self.route_def_path):
            read_file = gzip.open(self.route_def_path,"rt")
        else:
            read_file = open(self.route_def_path,"r")

        READ_GCELL = False
        READ_MACROS = False
        READ_NETS = False
        READ_PINS = False
        net = ''
        for line in read_file:
            line = line.lstrip()
            if line.startswith("COMPONENTS"):
                READ_MACROS = True
            elif line.startswith("END COMPONENTS"):
                READ_MACROS = False
            elif line.startswith("NETS"):
                READ_NETS =True
            elif line.startswith("END NETS") or line.startswith("SPECIALNETS"):
                READ_NETS = False
            elif line.startswith('PIN'):
                READ_PINS =True
            elif line.startswith('END PINS'):
                READ_PINS = False
            elif line.startswith("GCELLGRID"):
                READ_GCELL = True
            elif line.startswith("VIAS"):
                READ_GCELL = False
                if len(GCELLX) <= 2:
                    raise ValueError
                if int(GCELLX[0][0]) < int(GCELLX[-1][0]):
                    GCELLX.reverse()
                    GCELLY.reverse()

                top = GCELLY.pop()
                for i in range(top[1]-1):
                    self.gcell_coordinate_y.append(top[0]+(i+1)*top[2])
                for i in range(len(GCELLY)):
                    top = GCELLY.pop()
                    for i in range(top[1]):
                        self.gcell_coordinate_y.append(self.gcell_coordinate_y[-1]+top[2])
                self.gcell_coordinate_y = np.array(self.gcell_coordinate_y)

                top = GCELLX.pop()
                for i in range(top[1]-1):
                    self.gcell_coordinate_x.append(top[0]+(i+1)*top[2])
                for i in range(len(GCELLX)):
                    top = GCELLX.pop()
                    for i in range(top[1]):
                        self.gcell_coordinate_x.append(self.gcell_coordinate_x[-1]+top[2])
                self.gcell_coordinate_x = np.array(self.gcell_coordinate_x)

            if READ_GCELL:   # get gcell_coordinate
                instance = line.split()
                if not len(instance) == 8:
                    continue
                else:
                    gcell = [int(int(instance[2])),int(instance[4]),int(int(instance[6]))]  # at x do y step z
                    if 'Y' in line:
                        self.gcell_size[1] += int(instance[4])
                        GCELLY.append(gcell)

                    elif 'X' in line:
                        self.gcell_size[0] += int(instance[4])
                        GCELLX.append(gcell)

            if READ_MACROS :                                            # get route_instance_dict
                if "FIXED" in line or "PLACED" in line:
                    instance = line.split()
                    l = instance.index('(')
                    self.route_instance_dict[instance[1].replace('\\', '')] = [instance[2], (int(instance[l+1]), int(instance[l+2])), instance[l+4]]

            if READ_NETS:
                if line.startswith('-'):
                    net = line.split()[1].replace('\\', '')             # get route_net_dict
                    self.route_net_dict[net] = []

                elif line.startswith('('):                              # get pin names in each net
                    l = line.split()
                    n = 0
                    for k in l:
                        if k == '(':
                            self.route_net_dict[net].append(l[n+1].replace('\\', ''))
                        n += 1
            if READ_PINS:                                               # get route_pin_dict (for primary IO pins)
                if line.startswith('-'):
                    pin = line.split()[1]
                elif line.strip().startswith('+ LAYER'):
                    pin_rect = re.findall(r'\d+', line)
                    self.route_pin_dict[pin] = {}
                    self.route_pin_dict[pin]['layer'] = line.split()[2]
                    self.route_pin_dict[pin]['rect'] = [int(pin_rect[-4]), int(pin_rect[-3]), int(pin_rect[-2]), int(pin_rect[-1])]
                elif line.strip().startswith('+ PLACED'):
                    data = line.split()
                    self.route_pin_dict[pin]['location'] = [int(data[3]), int(data[4])]
                    self.route_pin_dict[pin]['direction'] = data[6]
        read_file.close()

    def compute_density(self, density, location_on_gcell):
        gcell_left, gcell_lower, gcell_right, gcell_upper = location_on_gcell
        if gcell_left == self.gcell_coordinate_x.size:  # avoid getting size+1 from bisect_left
            gcell_left = gcell_left - 1
        if gcell_lower == self.gcell_coordinate_y.size:
            gcell_lower = gcell_lower - 1
        if gcell_right == self.gcell_coordinate_x.size:
            gcell_right = gcell_right - 1
        if gcell_upper == self.gcell_coordinate_y.size:
            gcell_upper = gcell_upper - 1

        for j in my_range(gcell_left, gcell_right):
            for k in my_range(gcell_lower, gcell_upper):
                density[j, k] += 1
        return density

    def compute_density_with_overlap(self, density, location_on_coordinate, location_on_gcell):
        x_left, y_lower, x_right, y_upper = location_on_coordinate            
        gcell_left, gcell_lower, gcell_right, gcell_upper = location_on_gcell 
        if gcell_left == self.gcell_coordinate_x.size:  
            gcell_left = gcell_left - 1
        if gcell_lower == self.gcell_coordinate_y.size:
            gcell_lower = gcell_lower - 1
        if gcell_right == self.gcell_coordinate_x.size:
            gcell_right = gcell_right - 1
        if gcell_upper == self.gcell_coordinate_y.size:
            gcell_upper = gcell_upper - 1

        if x_left == self.gcell_coordinate_x[gcell_left-1]:  
            gcell_left = gcell_right
        if y_lower == self.gcell_coordinate_y[gcell_lower-1]:
            gcell_lower = gcell_upper
        for j in my_range(gcell_left, gcell_right):
            for k in my_range(gcell_lower, gcell_upper):
                if j == 0:
                    left = -10                             # the border of die is -10
                else:
                    left = self.gcell_coordinate_x[j - 1]
                if k == 0:
                    lower = -10 
                else:
                    lower = self.gcell_coordinate_y[k - 1]       
                right = self.gcell_coordinate_x[j]
                upper = self.gcell_coordinate_y[k]
                if (right - left) * (upper - lower) == 0:
                 print(right, left)
                overlap = ((min(right, x_right) - max(left, x_left)) * (min(upper, y_upper) - max(lower, y_lower))) / ((right - left) * (upper - lower))
                density[j,k] += overlap
        return density

    """
    Get cell_density (routability feature), request running read_place_def first. 
    """
    
    def compute_cell_density(self):
        cell_density = np.zeros(self.gcell_size)
        for n in self.place_instance_dict:
            instance = self.place_instance_dict[n]
            cell_x_left_gcell = bisect.bisect_left(self.gcell_coordinate_x, instance[1][0])
            cell_y_lower_gcell = bisect.bisect_left(self.gcell_coordinate_y, instance[1][1])
            cell_size = self.lef_dict[instance[0]]['size']
            direction = instance_direction_rect(instance[2])
            cell_x_right = instance[1][0] + cell_size[0] * direction[0] + cell_size[1] * direction[1]
            cell_y_upper = instance[1][1] + cell_size[0] * direction[2] + cell_size[1] * direction[3]
            cell_x_right_gcell = bisect.bisect_left(self.gcell_coordinate_x, cell_x_right)
            cell_y_upper_gcell = bisect.bisect_left(self.gcell_coordinate_y, cell_y_upper)
            cell_coordinate = [cell_x_left_gcell, cell_y_lower_gcell, cell_x_right_gcell, cell_y_upper_gcell]
            cell_density = self.compute_density(cell_density, cell_coordinate)
        self.cell_density = cell_density
        save(self.save_path, 'cell_density', self.save_name, self.cell_density)

    """
    Get RUDY related features (routability feature).
    """
    
    def get_IR_features(self):
        self.read_twf()
        self.read_power()
        self.get_power_map()
        self.get_IR()
                
    """
    Function used by get_IR_features. Read timing window file to get timing window.
    """
    
    def read_twf(self):
        with open(self.twf_path, 'r') as read_file: 
            for line in read_file:
                if "WAVEFORM" in line:
                    clk_data = line.split()
                    clk = int(float(clk_data[2]))
                    time_windows = np.linspace(-1, clk, self.n_time_window + 1)
                    time_windows = np.delete(time_windows, 0)
                elif "NET" in line:
                    if "CONSTANT" in line:
                        data = line.split()
                        name = data[2].replace('\\', '').replace('"', '')
                        pin_list = self.route_net_dict[name]
                        for cell_name in pin_list:
                            if cell_name not in self.tw_dict:
                                self.tw_dict[cell_name] = []
                            self.tw_dict[cell_name].append(0)
                    else:
                        data = line.split()

                        if data[2] == '*' or data[6] == '*':
                            name = data[1].replace('\\', '').replace('"', '')
                            pin_list = self.route_net_dict[name]
                            for cell_name in pin_list:
                                if cell_name not in self.tw_dict:
                                    self.tw_dict[cell_name] = []
                                self.tw_dict[cell_name].append(0)
                        else:
                            name = data[1].replace('\\', '').replace('"', '')
                            pin_list = self.route_net_dict[name]
                            time_arrive = data[2].split(':')
                            time_arrive.extend(data[6].split(':'))
                            time_arrive = [float(i) for i in time_arrive]
                            time_arrive_window = [min(time_arrive), max(time_arrive)]
                            tw_result = [bisect.bisect_left(time_windows, time_arrive_window[0]), bisect.bisect_left(time_windows, time_arrive_window[1])]
                            for cell_name in pin_list:
                                if cell_name not in self.tw_dict:
                                    self.tw_dict[cell_name] = []
                                self.tw_dict[cell_name].append(tw_result)
                
    """
    Function used by get_IR_features. Read instance power report.
    """
    
    def read_power(self):
        with open(self.power_path, 'r') as read_file:
            start = False
            read = False
            for line in read_file:
                if "Instance" in line:
                    start = True
                if start and line.startswith('Total'):
                    break
                if start:
                    if line.startswith('-'):
                        read = True
                    if read:
                        if len(line.split()) == 1:
                            name = line.split()[0].replace('\\', '')
                        elif len(line.split()) == 8:
                            if line.split()[-1] not in self.lef_dict or not self.lef_dict[line.split()[-1]]['type'] == 'std_cell':
                                continue
                            data = line.split()
                            if eval(data[0]) == 0:
                                if 'FILLER' in name:
                                    self.power_dict[name] = [0, float(data[2]), float(data[3]), float(data[4]),
                                                    'filler']
                                else:
                                    self.power_dict[name] = [0, float(data[2]), float(data[3]),float(data[4]), self.tw_dict[name]]

                            else:
                                self.power_dict[name] = [eval(data[1])/eval(data[0]), float(data[2]), float(data[3]), float(data[4]), self.tw_dict[name]]
                        elif len(line.split()) == 9:
                            if line.split()[-1] not in self.lef_dict or not self.lef_dict[line.split()[-1]]['type'] == 'std_cell':
                                continue
                            data = line.split()
                            name = data[0].replace('\\', '')
                            if eval(data[1]) == 0:
                                if 'FILLER' in name:
                                    self.power_dict[name] = [0, float(data[3]), float(data[4]), float(data[5]),
                                                    'filler']
                                else:
                                    self.power_dict[name] = [0, float(data[3]), float(data[4]), float(data[5]), self.tw_dict[name]]
                            else:
                                self.power_dict[name] = [eval(data[2])/eval(data[1]), float(data[3]), float(data[4]), float(data[5]), self.tw_dict[name]]
                
    """
    Function used by get_IR_features. Compute power map in GCell grids.
    """
    
    def get_power_map(self):
        window_shape = [self.n_time_window]
        window_shape.extend(self.gcell_size)
        self.power_t = np.zeros(window_shape)
        self.power_i = np.zeros(self.gcell_size)
        self.power_s = np.zeros(self.gcell_size)
        self.power_sca = np.zeros(self.gcell_size)
        self.power_all = np.zeros(self.gcell_size)
        power_map = np.zeros(self.gcell_size)
        for k, v in self.power_dict.items():
            if v[4] == 'filler':
                tw = [0]
            else:
                tw = v[4]
            instance = self.route_instance_dict[k]
            cell_size = self.lef_dict[instance[0]]['size']
            direction = instance_direction_rect(instance[2])
            cell_x_left = instance[1][0]
            cell_y_lower = instance[1][1]
            cell_x_right = cell_x_left + cell_size[0] * direction[0] + cell_size[1] * direction[1]
            cell_y_upper = cell_y_lower + cell_size[0] * direction[2] + cell_size[1] * direction[3]
            cell_x_left_gcell = bisect.bisect_left(self.gcell_coordinate_x, cell_x_left)
            cell_y_lower_gcell = bisect.bisect_left(self.gcell_coordinate_y, cell_y_lower)
            cell_x_right_gcell = bisect.bisect_left(self.gcell_coordinate_x, cell_x_right)
            cell_y_upper_gcell = bisect.bisect_left(self.gcell_coordinate_y, cell_y_upper)
            location = [cell_x_left, cell_y_lower, cell_x_right, cell_y_upper]
            location_gcell = [cell_x_left_gcell, cell_y_lower_gcell, cell_x_right_gcell, cell_y_upper_gcell]
            tmp_power_map = np.zeros(self.gcell_size)
            power_map += self.compute_density_with_overlap(tmp_power_map, location, location_gcell)
            n_pin = len(tw)
            self.power_i += power_map * v[1] * n_pin
            self.power_s += power_map * v[2] * n_pin
            self.power_sca += power_map * ((v[1] + v[2]) * v[0] + v[3]) * n_pin
            self.power_all += power_map * (v[1] + v[2] + v[3]) * n_pin
            if tw:
                for i in tw:
                    if i == 0:
                        pass
                    else:
                        self.power_t[i[0]:i[1]+1, :, :] += power_map * ((v[1] + v[2]) * v[0] + v[3])
        save(self.save_path, 'IR_drop/power_t', self.save_name, self.power_t)
        save(self.save_path, 'IR_drop/power_i', self.save_name, self.power_i)
        save(self.save_path, 'IR_drop/power_s', self.save_name, self.power_s)
        save(self.save_path, 'IR_drop/power_sca', self.save_name, self.power_sca)
        save(self.save_path, 'IR_drop/power_all', self.save_name, self.power_all)

    """
    Function used by get_IR_features. Read IR drop reports.
    """
    
    def get_IR(self):
        self.ir_map = np.zeros(self.gcell_size)
        with open(self.ir_path, 'r') as read_file:
            read = False
            first_flag = False
            for line in read_file:
                if line.startswith('Range'):
                    read = False
                if read:
                    data = line.split()
                    if not data[1] == 'M4':
                        first_flag = True
                    if first_flag:
                        gcell_x = bisect.bisect_left(self.gcell_coordinate_x, float(data[2]) * self.unit)
                        gcell_y = bisect.bisect_left(self.gcell_coordinate_y, float(data[3]) * self.unit)
                        if float(data[0]) > self.ir_map[gcell_x, gcell_y]:
                            self.ir_map[gcell_x, gcell_y] = float(data[0])   #v to mv *1000  % /100
                if line.startswith('ir'):
                    read = True
        save(self.save_path, 'IR_drop/IR_drop', self.save_name, self.ir_map)
        


