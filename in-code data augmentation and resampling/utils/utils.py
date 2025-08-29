# from importlib import util
# from pydoc import locate          # veraltet
from importlib import import_module
import inspect


def argparse_summary(arg_list, parser):
    arg_dict = vars(arg_list)
    action_groups_dict = {}
    # for i in range(len(parser._action_groups)):  # veraltet
    #     action_groups_dict[parser._action_groups[i].title] = []  # veraltet
    for group in parser._action_groups:
        action_groups_dict[group.title] = []
    # for j in parser._actions:  # veraltet
    #     if j.dest == "help":  # veraltet
    #         continue  # veraltet
    #     try:  # veraltet
    #         action_groups_dict[j.container.title].append(
    #             (j.dest, arg_dict[j.dest]))  # veraltet
    #     except:  # veraltet
    #         print(f"not working: {j.dest}")  # veraltet
    for group in parser._action_groups:
        for action in group._group_actions:
            if action.dest == "help":
                continue
            try:
                action_groups_dict[group.title].append(
                    (action.dest, arg_dict.get(action.dest)))
            except KeyError:  # ersetzt bare except
                print(f"not working: {action.dest}")

    value = "########################ArgParseSummaryStart########################"
    len_group_var = 55
    for k in parser._action_groups:
        group = k.title
        length_filler = len_group_var - len(group)
        length_filler1 = length_filler - (length_filler // 2)
        length_filler2 = length_filler - length_filler1
        value += f"\n{''.join(['-']*length_filler1)}{group}{''.join(['-']*length_filler2)}"
        for l in action_groups_dict[group]:
            value += "\n  {0:<25s}: {1:21s}  ".format(l[0], str(l[1]))
    value += "\n########################ArgParseSummaryEnd########################"
    print(value)


def get_class_by_path(dot_path=None):
    if dot_path:
        # MyClass = locate(dot_path)            # veraltet
        module_name, class_name = dot_path.rsplit(".", 1)
        module = import_module(module_name)
        MyClass = getattr(module, class_name)
        assert inspect.isclass(MyClass), f"Could not load {dot_path}"
        return MyClass
    else:
        return None


def get_function_by_path(dot_path=None):
    if dot_path:
        # myfunction = locate(dot_path)
        module_name, func_name = dot_path.rsplit(".", 1)
        module = import_module(module_name)
        myfunction = getattr(module, func_name)
        assert inspect.isfunction(myfunction), f"Could not load {dot_path}"
        return myfunction
    else:
        return None


def get_model_by_function_path(hparams):
    model_constructor = get_function_by_path("models." + hparams.model)
    model = model_constructor(hparams)
    return model


def get_model_by_class_path(hparams):
    ModelClass = get_class_by_path("models." + hparams.model)
    model = ModelClass(hparams)
    return model


def get_dataset_by_class_path(hparams):
    DatasetClass = get_class_by_path("datasets." + hparams.dataset)
    dataset = DatasetClass(hparams)
    return dataset
