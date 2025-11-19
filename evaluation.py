import matplotlib.pyplot as plt
from matplotlib.ticker import NullLocator
import pandas as pd
import seaborn as sns
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    RocCurveDisplay,
    classification_report,
    matthews_corrcoef,
    roc_auc_score,
)


def calculate_importance_gains(model, columns) -> pd.DataFrame:
    """Вычисляет важность признаков (information gain) в процентном выражении.

    Вычисляет относительную важность признаков из обученной модели, преобразует их
    в проценты от общей важности и возвращает отсортированный DataFrame.

    Parameters
    ----------
    model : decision tree model like
        Модель, из которой извлекаются важности признаков. Должна иметь атрибут feature_importances_
    columns : list-like
        Названия признаков, соответствующие индексам feature_importances.

    Returns
    -------
    pd.DataFrame
        _description_
    """
    feature_importances_percent = pd.DataFrame(
        data=(
            model.feature_importances_ / model.feature_importances_.sum() * 100
        ).round(3),
        index=columns,
        columns=["information gain (%)"],
    ).sort_values(by="information gain (%)", ascending=False)
    return feature_importances_percent


def plot_feature_importances(
    feature_importances_percent: pd.DataFrame, font_size: int = 18
):
    """Строит столбчатую диаграмму важности признаков.

    Визуализирует важность признаков в виде горизонтальной столбчатой диаграммы,
    где признаки отсортированы по степени важности (information gain).

    Parameters
    ----------
    feature_importances_percent : pd.DataFrame
        DataFrame с важностью признаков в процентном выражении.
        Должен содержать колонку 'information gain (%)' и индекс с названиями признаков.
    font_size : int
        Размер шрифта для заголовков и подписей осей, по умолчанию 18.
    """
    plt.figure(figsize=(19, 6))
    ax = sns.barplot(
        feature_importances_percent,
        x="information gain (%)",
        y=feature_importances_percent.index,
    )
    ax.xaxis.set_major_locator(NullLocator())
    plt.title("Значимость факторов", fontsize=font_size)
    plt.xlabel("Information Gain", fontsize=font_size)
    plt.ylabel("Фактор", fontsize=font_size)
    plt.yticks(fontsize=font_size)
    plt.show()


def evaluate_classification(y_true, y_pred) -> None:
    """Выводит основные метрики качества для задачи классификации.

    Отображает:
    - precision, recall, f1-score для каждого класса;
    - macro avg, weighted avg по этим метрикам;
    - accuracy;
    - Matthews Correlation Coefficient (MCC).

    Parameters
    ----------
    y_true : np.array
        Истинные значения целевой переменной.
    y_pred : np.array
        Предсказанные значения целевой переменной.
    """
    print(
        classification_report(
            y_true,
            y_pred,
            digits=3,
        )
    )
    print(f"MCC равен {matthews_corrcoef(y_true, y_pred):.3f}")


def plot_confusion_matrix(model, X, y_true, title: str, font_size: int = 14) -> None:
    """Визуализирует матрицу ошибок для задачи классификации.

    Строит нормализованную матрицу ошибок, где каждая ячейка показывает
    долю объектов класса относительно всех объектов этого класса.

    Parameters
    ----------
    model : estimator object
        Обученная модель scikit-learn-like.
    X : array-like
        Матрица признаков для оценки модели.
    y_true : np.array
        Истинные значения целевой переменной.
    title : str
        Заголовок графика.
    font_size : int
        Размер шрифта для заголовков и подписей осей, по умолчанию 14.
    """
    plt.rcParams.update({"font.size": font_size})
    matrix = ConfusionMatrixDisplay.from_estimator(
        model,
        X,
        y_true,
        values_format=".3g",
        normalize="true",
    )
    fig = matrix.ax_.get_figure()
    matrix.ax_.set_ylabel("Фактический класс")
    matrix.ax_.set_xlabel("Предсказанный класс")
    matrix.ax_.set_title(title)
    fig.set_figwidth(12)
    fig.set_figheight(7)


def plot_auc_roc_curve(model, y_true, X, pos_label: str, font_size: int = 18) -> None:
    """Строит ROC-кривую и вычисляет AUC для задачи бинарной классификации.

    Parameters
    ----------
    model : estimator object
        Обученная модель scikit-learn-like.
    y_true : np.array
        Истинные значения целевой переменной.
    X : array-like
        Матрица признаков для генерации предсказаний.
    pos_label : str
        Метка положительного класса, для которого строится ROC-кривая.
    font_size : int, optional
        Размер шрифта для всех текстовых элементов графика, по умолчанию 18.
    """
    y_pred_prob = model.predict_proba(X)[:, 1]
    auc_score = roc_auc_score(y_true, y_pred_prob)
    fig, ax = plt.subplots(figsize=(21, 7))
    display = RocCurveDisplay.from_predictions(
        y_true,
        y_pred_prob,
        pos_label=pos_label,
        plot_chance_level=True,
        ax=ax,
        curve_kwargs={
            "color": "darkorange",
            "label": f"Модель (AUC = {auc_score:.3f})",
        },
    )
    display.ax_.set_xlabel("Доля ложных срабатываний", fontsize=font_size)
    display.ax_.set_ylabel("Доля положительных результатов", fontsize=font_size)
    display.ax_.set_title("ROC-кривая", fontsize=font_size)
    display.ax_.legend(shadow=True, fontsize=font_size)
    plt.show()
