import os.path as osp
import re
import tokenize

'''
Thanks the code from https://github.com/open-mmlab/mmcv/blob/master/mmcv/utils/config.py wrote by Open-MMLab.
The `Config` class here uses some parts of this reference.
'''


def check_file_exist(filename, msg_tmpl='file "{}" does not exist'):
    if not osp.isfile(filename):
        raise FileNotFoundError(msg_tmpl.format(filename))


class Config:
    def __init__(self, cfg_dict=None, filename=None):
        if cfg_dict is None:
            cfg_dict = {}
        elif not isinstance(cfg_dict, dict):
            raise TypeError(f'cfg_dict must be a dict, got {type(cfg_dict)}')
        if filename is not None:
            cfg_dict = self._file2dict(filename)
        self._cfg_dict = cfg_dict
        self._filename = filename

    @staticmethod
    def _substitute_predefined_vars(source, filename):
        basename = osp.basename(filename)
        stem, extension = osp.splitext(basename)
        variables = {
            'fileDirname': osp.dirname(filename),
            'fileBasename': basename,
            'fileBasenameNoExtension': stem,
            'fileExtname': extension,
        }
        for name, value in variables.items():
            replacement = value.replace('\\', '/')
            pattern = r'\{\{\s*' + name + r'\s*\}\}'
            source = re.sub(pattern, lambda match: replacement, source)
        return source

    @staticmethod
    def _file2dict(filename, use_predefined_variables=True):
        filename = osp.abspath(osp.expanduser(filename))
        check_file_exist(filename)
        if osp.splitext(filename)[1] != '.py':
            raise ValueError('Only Python configuration files are supported.')

        with tokenize.open(filename) as config_file:
            source = config_file.read()
        if use_predefined_variables:
            source = Config._substitute_predefined_vars(source, filename)

        namespace = {'__file__': filename, '__name__': '__config__'}
        exec(compile(source, filename, 'exec'), namespace)
        return {name: value for name, value in namespace.items() if not name.startswith('__')}

    @staticmethod
    def fromfile(filename, use_predefined_variables=True):
        config = Config(Config._file2dict(filename, use_predefined_variables))
        config._filename = filename
        return config
