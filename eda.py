"""
Exploratory Data Analysis Module
Provides comprehensive EDA with visualizations and insights.
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from scipy import stats
import warnings
warnings.filterwarnings('ignore')

# Set style for better-looking plots
try:
    plt.style.use('seaborn-v0_8-darkgrid')
except OSError:
    try:
        plt.style.use('seaborn-darkgrid')
    except OSError:
        plt.style.use('ggplot')
sns.set_palette("husl")


class EDA:
    """Class for performing exploratory data analysis."""
    
    def __init__(self, df, target_column='PM2_5'):
        """
        Initialize EDA.
        
        Args:
            df: DataFrame to analyze
            target_column: Name of the target variable
        """
        self.df = df
        self.target_column = target_column
        self.insights = []
        
    def basic_statistics(self):
        """Generate basic statistical summary."""
        print("=" * 50)
        print("BASIC STATISTICS")
        print("=" * 50)
        
        stats_summary = self.df.describe()
        print("\nDescriptive Statistics:")
        print(stats_summary)
        
        # Add insights
        if self.target_column in self.df.columns:
            target_mean = self.df[self.target_column].mean()
            target_std = self.df[self.target_column].std()
            self.insights.append(f"Target variable ({self.target_column}) has mean: {target_mean:.2f}, std: {target_std:.2f}")
        
        return stats_summary
    
    def correlation_analysis(self, figsize=(12, 10)):
        """Analyze correlations between variables."""
        print("\n" + "=" * 50)
        print("CORRELATION ANALYSIS")
        print("=" * 50)
        
        # Select numerical columns
        numerical_cols = self.df.select_dtypes(include=[np.number]).columns.tolist()
        corr_matrix = self.df[numerical_cols].corr()
        
        print("\nCorrelation Matrix:")
        print(corr_matrix)
        
        # Find highly correlated features with target
        if self.target_column in corr_matrix.columns:
            target_corr = corr_matrix[self.target_column].abs().sort_values(ascending=False)
            print(f"\nFeatures most correlated with {self.target_column}:")
            print(target_corr.head(10))
            
            # Add insights
            top_corr = target_corr[target_corr.index != self.target_column].head(3)
            self.insights.append(
                f"Top 3 features correlated with {self.target_column}: "
                f"{', '.join([f'{col} ({val:.3f})' for col, val in top_corr.items()])}"
            )
        
        # Create visualization
        plt.figure(figsize=figsize)
        mask = np.triu(np.ones_like(corr_matrix, dtype=bool))
        sns.heatmap(corr_matrix, mask=mask, annot=True, fmt='.2f', 
                   cmap='coolwarm', center=0, square=True, linewidths=1)
        plt.title('Correlation Heatmap', fontsize=16, fontweight='bold')
        plt.tight_layout()
        plt.savefig('correlation_heatmap.png', dpi=300, bbox_inches='tight')
        plt.close()
        print("\nCorrelation heatmap saved as 'correlation_heatmap.png'")
        
        return corr_matrix
    
    def distribution_analysis(self, figsize=(15, 10)):
        """Analyze distributions of variables."""
        print("\n" + "=" * 50)
        print("DISTRIBUTION ANALYSIS")
        print("=" * 50)
        
        numerical_cols = self.df.select_dtypes(include=[np.number]).columns.tolist()
        n_cols = len(numerical_cols)
        
        if n_cols == 0:
            print("No numerical columns found for distribution analysis")
            return
        
        # Create subplots
        n_rows = (n_cols + 2) // 3
        fig, axes = plt.subplots(n_rows, 3, figsize=figsize)
        axes = axes.flatten() if n_cols > 1 else [axes]
        
        for idx, col in enumerate(numerical_cols[:len(axes)]):
            ax = axes[idx]
            
            # Histogram with KDE
            self.df[col].hist(bins=50, ax=ax, alpha=0.7, edgecolor='black')
            ax.set_title(f'Distribution of {col}', fontweight='bold')
            ax.set_xlabel(col)
            ax.set_ylabel('Frequency')
            
            # Add statistics
            mean_val = self.df[col].mean()
            median_val = self.df[col].median()
            ax.axvline(mean_val, color='red', linestyle='--', label=f'Mean: {mean_val:.2f}')
            ax.axvline(median_val, color='green', linestyle='--', label=f'Median: {median_val:.2f}')
            ax.legend()
            
            # Check for skewness
            skewness = stats.skew(self.df[col].dropna())
            if abs(skewness) > 1:
                self.insights.append(f"{col} is highly skewed (skewness: {skewness:.2f})")
        
        # Hide unused subplots
        for idx in range(len(numerical_cols), len(axes)):
            axes[idx].axis('off')
        
        plt.tight_layout()
        plt.savefig('distributions.png', dpi=300, bbox_inches='tight')
        plt.close()
        print("Distribution plots saved as 'distributions.png'")
    
    def target_analysis(self, figsize=(12, 5)):
        """Analyze the target variable in detail."""
        if self.target_column not in self.df.columns:
            print(f"Target column '{self.target_column}' not found in dataset")
            return
        
        print("\n" + "=" * 50)
        print("TARGET VARIABLE ANALYSIS")
        print("=" * 50)
        
        target = self.df[self.target_column]
        
        print(f"\nTarget: {self.target_column}")
        print(f"Mean: {target.mean():.2f}")
        print(f"Median: {target.median():.2f}")
        print(f"Std: {target.std():.2f}")
        print(f"Min: {target.min():.2f}")
        print(f"Max: {target.max():.2f}")
        print(f"Skewness: {stats.skew(target):.2f}")
        print(f"Kurtosis: {stats.kurtosis(target):.2f}")
        
        # Create visualization
        fig, axes = plt.subplots(1, 2, figsize=figsize)
        
        # Histogram
        axes[0].hist(target, bins=50, edgecolor='black', alpha=0.7)
        axes[0].axvline(target.mean(), color='red', linestyle='--', label=f'Mean: {target.mean():.2f}')
        axes[0].axvline(target.median(), color='green', linestyle='--', label=f'Median: {target.median():.2f}')
        axes[0].set_title(f'Distribution of {self.target_column}', fontweight='bold')
        axes[0].set_xlabel(self.target_column)
        axes[0].set_ylabel('Frequency')
        axes[0].legend()
        
        # Box plot
        axes[1].boxplot(target, vert=True)
        axes[1].set_title(f'Box Plot of {self.target_column}', fontweight='bold')
        axes[1].set_ylabel(self.target_column)
        
        plt.tight_layout()
        plt.savefig('target_analysis.png', dpi=300, bbox_inches='tight')
        plt.close()
        print("\nTarget analysis plots saved as 'target_analysis.png'")
    
    def feature_target_relationships(self, top_n=6, figsize=(15, 10)):
        """Analyze relationships between features and target."""
        if self.target_column not in self.df.columns:
            print(f"Target column '{self.target_column}' not found")
            return
        
        print("\n" + "=" * 50)
        print("FEATURE-TARGET RELATIONSHIPS")
        print("=" * 50)
        
        numerical_cols = self.df.select_dtypes(include=[np.number]).columns.tolist()
        feature_cols = [col for col in numerical_cols if col != self.target_column]
        
        # Get top correlated features
        corr_matrix = self.df[numerical_cols].corr()
        if self.target_column in corr_matrix.columns:
            target_corr = corr_matrix[self.target_column].abs().sort_values(ascending=False)
            top_features = target_corr[target_corr.index != self.target_column].head(top_n).index.tolist()
        else:
            top_features = feature_cols[:top_n]
        
        # Create scatter plots
        n_cols = 3
        n_rows = (len(top_features) + n_cols - 1) // n_cols
        fig, axes = plt.subplots(n_rows, n_cols, figsize=figsize)
        axes = axes.flatten() if len(top_features) > 1 else [axes]
        
        for idx, feature in enumerate(top_features[:len(axes)]):
            ax = axes[idx]
            ax.scatter(self.df[feature], self.df[self.target_column], alpha=0.5, s=10)
            ax.set_xlabel(feature)
            ax.set_ylabel(self.target_column)
            ax.set_title(f'{feature} vs {self.target_column}', fontweight='bold')
            
            # Add trend line
            z = np.polyfit(self.df[feature].dropna(), 
                          self.df.loc[self.df[feature].notna(), self.target_column], 1)
            p = np.poly1d(z)
            ax.plot(self.df[feature].sort_values(), 
                   p(self.df[feature].sort_values()), "r--", alpha=0.8, linewidth=2)
        
        # Hide unused subplots
        for idx in range(len(top_features), len(axes)):
            axes[idx].axis('off')
        
        plt.tight_layout()
        plt.savefig('feature_target_relationships.png', dpi=300, bbox_inches='tight')
        plt.close()
        print("Feature-target relationship plots saved as 'feature_target_relationships.png'")
    
    def missing_values_analysis(self):
        """Analyze missing values in the dataset."""
        print("\n" + "=" * 50)
        print("MISSING VALUES ANALYSIS")
        print("=" * 50)
        
        missing = self.df.isnull().sum()
        missing_pct = (missing / len(self.df)) * 100
        
        missing_df = pd.DataFrame({
            'Column': missing.index,
            'Missing Count': missing.values,
            'Missing Percentage': missing_pct.values
        })
        missing_df = missing_df[missing_df['Missing Count'] > 0].sort_values('Missing Count', ascending=False)
        
        if len(missing_df) > 0:
            print("\nColumns with missing values:")
            print(missing_df)
            self.insights.append(f"{len(missing_df)} columns have missing values")
        else:
            print("\nNo missing values found in the dataset")
            self.insights.append("No missing values in the dataset")
        
        return missing_df
    
    def generate_insights_report(self):
        """Generate a summary report of insights."""
        print("\n" + "=" * 50)
        print("EDA INSIGHTS SUMMARY")
        print("=" * 50)
        
        for i, insight in enumerate(self.insights, 1):
            print(f"{i}. {insight}")
        
        return self.insights
    
    def run_full_eda(self):
        """Run complete EDA pipeline."""
        print("\n" + "=" * 60)
        print("EXPLORATORY DATA ANALYSIS")
        print("=" * 60)
        
        # Basic statistics
        self.basic_statistics()
        
        # Missing values
        self.missing_values_analysis()
        
        # Distributions
        self.distribution_analysis()
        
        # Target analysis
        self.target_analysis()
        
        # Correlations
        self.correlation_analysis()
        
        # Feature-target relationships
        self.feature_target_relationships()
        
        # Generate insights
        insights = self.generate_insights_report()
        
        print("\n" + "=" * 60)
        print("EDA COMPLETE")
        print("=" * 60)
        
        return insights
