"""Pinned adapted profiles; preview keeps its original on-disk paths."""
PROFILES = {
    'caveling-step100': {
        'file': 'Caveling-2-Mini-GSQ-RCO-IQ3_S-DFlash2-Pi-14b5b5a.basalt',
        'input': 'pi-step100', 'work': 'caveling-step100-merge', 'manifest': 'caveling-step100',
        'reasoning_effort': 'high',
        'reference_sha256': '94dbd98f61996c832de17f8d72d31475af63dede805d5f1e9adf181d84f7783e',
    },
    'pi': {
        'file': 'Inkling-2-Mini-GSQ-RCO-IQ3_S-DFlash2-Pi-14b5b5a.basalt',
        'input': 'pi-step100', 'work': 'pi-step100-merge', 'manifest': 'pi',
        'reasoning_effort': 'high',
        'reference_sha256': '4d17bcad612e8318875f122d403bc5b3356733c8a9dd276c0ba84b338caa6f07',
    },
    'pi-preview': {
        'file': 'Inkling-2-Mini-GSQ-RCO-IQ3_S-DFlash2-Pi-7788a53.basalt',
        'input': 'pi', 'work': 'pi-merge', 'manifest': 'pi-preview',
        'reasoning_effort': 'none',
        'reference_sha256': '8e5cd88cc5c7ae75e08f9a690e48fe86f6bdf30d91af265d2feebf06c14385cb',
    },
}


def stamp_matches(record, profile, filename):
    # A pre-step100 stamp called preview "pi"; the full filename disambiguates it.
    return (record.get('pass') is True and record.get('file') == filename
            and (record.get('profile') == profile
                 or (profile == 'pi-preview' and record.get('profile') == 'pi'
                     and filename == PROFILES['pi-preview']['file'])))
