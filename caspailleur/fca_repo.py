def fetch_metadata():
    url = 'https://fcarepository.org/contexts.yaml'

    from urllib.request import urlopen
    from yaml import load, CLoader
    import pandas as pd

    context_info = pd.DataFrame(load(urlopen(url), CLoader)).T
    for f in ['objects', 'attributes']:
        flg = context_info[f].isna()
        context_info.loc[flg, f] = context_info[flg]['size'].map(lambda v: dict.__or__(*v).get(f, None))
    context_info = context_info.drop(columns='size')
    context_info.index.name = 'filename'
    return context_info


def fetch_context(context_name: str) -> tuple['FormalContext', dict[str]]:
    """Download a formal context from the (git) repository of contexts.

    Go to 'https://fcarepository.org' for more information on the repo.
    """
    import urllib.request
    import yaml
    from caspailleur import FormalContext

    context_name = context_name + '.cxt' if not context_name.endswith('.cxt') else context_name

    data_url = f"https://github.com/fcatools/contexts/raw/main/contexts/{context_name}"
    context_data = urllib.request.urlopen(data_url).read().decode("utf-8")

    metadata_url = "https://raw.githubusercontent.com/fcatools/contexts/refs/heads/main/contexts.yaml"
    metadata = yaml.safe_load(urllib.request.urlopen(metadata_url))[context_name]
    return FormalContext.read_cxt(context_data), metadata
