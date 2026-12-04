from typing import Optional


class ExportConfigMixin(object):
    def export_config(self, d:Optional[dict]=None):
        if d is None:
            d = {}
        d["class"] = self.__class__.__name__
        return d