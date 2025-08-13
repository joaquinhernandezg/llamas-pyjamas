import os
import numpy as np
import re
import pickle
import napari


def find_traces(traces_path):
    # traces are of the form LLAMAS_master_{channel}_{bench}_{side}_trace.pkl

    pattern = re.compile(r'LLAMAS_master_(\w+)_(\w+)_(\w+)_traces\.pkl')

    files = os.listdir(traces_path)
    viewer = napari.Viewer()



    for filename in files:
        match = pattern.match(filename)
        if match:
            channel, bench, side = match.groups()
            with open(os.path.join(traces_path, filename) ,'rb') as tracer:
                trace = pickle.load(tracer)

            data, fiberimg, profimg = trace.data, trace.fiberimg, trace.profimg
            layer = viewer.add_image(data, name=f'{channel}_{bench}_{side}_data', rgb=False)

    napari.run()







if __name__ == "__main__":
    traces_path = '/data/estudiantes/jhernandez/JorgeReduction/LLAMAS/LLAMAS_REDUCTION/2025-05-22/pyjamas_reduction/output/trace'
    find_traces(traces_path)